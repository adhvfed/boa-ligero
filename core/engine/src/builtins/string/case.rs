use std::sync::LazyLock;

use cow_utils::CowUtils;

use crate::{
    Context, JsResult, JsStr, JsString,
    error::JsNativeError,
    string::{CodePoint, Latin1JsStringBuilder, Utf16JsStringBuilder},
    vm::NATIVE_WORK_CHUNK,
};

use super::String;

const CASE_CHUNK: usize = NATIVE_WORK_CHUNK / 8;
const NON_LATIN1: u16 = 0x100;

// Derive the tables from the same Unicode data as the general default-case
// algorithm. A non-Latin-1 or expanding mapping uses the code-point path.
static UPPER_LATIN1: LazyLock<[u16; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| latin1_mapping(char::from(i as u8).to_uppercase())));
static LOWER_LATIN1: LazyLock<[u16; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| latin1_mapping(char::from(i as u8).to_lowercase())));

fn latin1_mapping(mut mapping: impl Iterator<Item = char>) -> u16 {
    let first = mapping.next().expect("a default case mapping is nonempty");
    if mapping.next().is_none() {
        return u8::try_from(u32::from(first)).map_or(NON_LATIN1, u16::from);
    }
    NON_LATIN1
}

pub(super) fn default_case<const UPPER: bool>(
    string: JsString,
    context: &mut Context,
) -> JsResult<JsString> {
    context.charge_native_work(string.len() as u64)?;
    let text = string.as_str();
    if text.is_latin1() {
        return latin1_case::<UPPER>(string, context);
    } else if !UPPER && let crate::string::JsStrVariant::Utf16(units) = text.variant() {
        for block in units.chunks(CASE_CHUNK) {
            if context.requires_execution_checkpoints() {
                context.check_deadline_and_interrupt()?;
            }
            // Final sigma is the only contextual default mapping. Preserve
            // the whole context when delegating it to Rust's string mapping.
            if block.contains(&0x03A3) {
                return map_segments::<true>(text, context, |segment, output| {
                    output.context.charge_native_work(segment.len() as u64)?;
                    output.append_str(&segment.cow_to_lowercase())
                });
            }
        }
    }

    scalar_case::<UPPER>(text, context)
}

fn scalar_case<const UPPER: bool>(text: JsStr<'_>, context: &mut Context) -> JsResult<JsString> {
    let mut output = CaseOutput::new(text.len(), context);
    for point in text.code_points() {
        match point {
            CodePoint::UnpairedSurrogate(unit) => output.append_unit(unit)?,
            CodePoint::Unicode(c) if c.is_ascii() => {
                let mapped = if UPPER {
                    c.to_ascii_uppercase()
                } else {
                    c.to_ascii_lowercase()
                };
                output.append_unit(mapped as u16)?;
            }
            CodePoint::Unicode(c) => {
                if UPPER {
                    for mapped in c.to_uppercase() {
                        output.append_char(mapped)?;
                    }
                } else {
                    for mapped in c.to_lowercase() {
                        output.append_char(mapped)?;
                    }
                }
            }
        }
    }
    output.finish()
}

/// Cases one-byte strings without transcoding. An unchanged input can reuse
/// its allocation, while expanding and wide mappings take the scalar path.
fn latin1_case<const UPPER: bool>(string: JsString, context: &mut Context) -> JsResult<JsString> {
    let text = string.as_str();
    let bytes = text.as_latin1().expect("the input is Latin-1");
    let metered = context.requires_execution_checkpoints();
    let mut ascii = true;
    let mut changes = false;
    for block in bytes.chunks(CASE_CHUNK) {
        if metered {
            context.check_deadline_and_interrupt()?;
        }
        ascii &= block.is_ascii();
        changes |= if UPPER {
            block.iter().any(u8::is_ascii_lowercase)
        } else {
            block.iter().any(u8::is_ascii_uppercase)
        };
    }

    let table = (!ascii).then(|| {
        if UPPER {
            &*UPPER_LATIN1
        } else {
            &*LOWER_LATIN1
        }
    });
    if let Some(table) = table {
        for block in bytes.chunks(CASE_CHUNK) {
            if metered {
                context.check_deadline_and_interrupt()?;
            }
            for &byte in block {
                let mapped = table[usize::from(byte)];
                if mapped == NON_LATIN1 {
                    return scalar_case::<UPPER>(text, context);
                }
                changes |= mapped != u16::from(byte);
            }
        }
    }
    if !changes {
        return Ok(string);
    }

    context.charge_native_work(bytes.len() as u64)?;
    let mut output = Latin1JsStringBuilder::with_capacity(bytes.len());
    for block in bytes.chunks(CASE_CHUNK) {
        if metered {
            context.check_deadline_and_interrupt()?;
        }
        let start = output.len();
        output.extend_from_slice(block);
        // SAFETY: Both mappings write only Latin-1 code units. The entries
        // that cannot be represented in one byte were rejected above.
        let written = &mut unsafe { output.as_mut_slice() }[start..];
        if let Some(table) = table {
            for byte in written {
                *byte = table[usize::from(*byte)] as u8;
            }
        } else if UPPER {
            written.make_ascii_uppercase();
        } else {
            written.make_ascii_lowercase();
        }
    }
    // SAFETY: The result contains only Latin-1 code units.
    Ok(unsafe { output.build_as_latin1() })
}

#[cfg(feature = "intl")]
pub(super) fn locale_case<const UPPER: bool>(
    text: JsStr<'_>,
    mapper: icu_casemap::CaseMapperBorrowed<'_>,
    locale: &icu_locale::LanguageIdentifier,
    context: &mut Context,
) -> JsResult<JsString> {
    use writeable::Writeable;

    context.charge_native_work(text.len() as u64)?;
    map_segments::<false>(text, context, |segment, output| {
        output.context.charge_native_work(segment.len() as u64)?;
        let mut sink = LocalizedCaseOutput {
            output,
            error: None,
        };
        let result = if UPPER {
            mapper.uppercase(segment, locale).write_to(&mut sink)
        } else {
            mapper.lowercase(segment, locale).write_to(&mut sink)
        };
        result.map_err(|_| {
            sink.error
                .expect("the case writer reports the engine error")
        })
    })
}

/// Converts contiguous valid text and copies lone surrogates. An ASCII space
/// breaks the default final-sigma context, so guarded default conversion may
/// also flush at a space without changing contextual casing.
fn map_segments<const SPLIT_AT_SPACE: bool>(
    text: JsStr<'_>,
    context: &mut Context,
    mut transform: impl FnMut(&str, &mut CaseOutput<'_>) -> JsResult<()>,
) -> JsResult<JsString> {
    let mut output = CaseOutput::new(text.len(), context);
    let mut segment = std::string::String::new();
    for (i, point) in text.code_points().enumerate() {
        if output.metered && i % CASE_CHUNK == 0 {
            output.context.check_deadline_and_interrupt()?;
        }
        match point {
            CodePoint::Unicode(c) => {
                segment.push(c);
                if SPLIT_AT_SPACE && output.metered && c == ' ' && segment.len() >= CASE_CHUNK {
                    transform(&segment, &mut output)?;
                    segment.clear();
                }
            }
            CodePoint::UnpairedSurrogate(unit) => {
                if !segment.is_empty() {
                    transform(&segment, &mut output)?;
                    segment.clear();
                }
                output.append_unit(unit)?;
            }
        }
    }
    if !segment.is_empty() {
        transform(&segment, &mut output)?;
    }
    output.finish()
}

struct CaseOutput<'a> {
    builder: Utf16JsStringBuilder,
    context: &'a mut Context,
    metered: bool,
    charged: usize,
}

impl<'a> CaseOutput<'a> {
    fn new(capacity: usize, context: &'a mut Context) -> Self {
        let metered = context.requires_execution_checkpoints();
        Self {
            builder: Utf16JsStringBuilder::with_capacity(capacity),
            context,
            metered,
            charged: 0,
        }
    }

    fn check_length(&self, additional: u64) -> JsResult<()> {
        let length = self.builder.len() as u64 + additional;
        if length > String::MAX_STRING_LENGTH as u64 {
            return Err(JsNativeError::range()
                .with_message("Invalid string length")
                .into());
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> JsResult<()> {
        if self.metered && self.builder.len() - self.charged >= CASE_CHUNK {
            self.charge()?;
        }
        Ok(())
    }

    fn append_unit(&mut self, unit: u16) -> JsResult<()> {
        self.check_length(1)?;
        self.builder.push(unit);
        self.checkpoint()
    }

    fn append_char(&mut self, c: char) -> JsResult<()> {
        if let Ok(unit) = u16::try_from(u32::from(c)) {
            return self.append_unit(unit);
        }
        self.check_length(2)?;
        self.builder.extend_from_slice(c.encode_utf16(&mut [0; 2]));
        self.checkpoint()
    }

    fn append_str(&mut self, text: &str) -> JsResult<()> {
        for c in text.chars() {
            self.append_char(c)?;
        }
        Ok(())
    }

    fn charge(&mut self) -> JsResult<()> {
        let len = self.builder.len();
        self.context
            .charge_native_work((len - self.charged) as u64)?;
        self.charged = len;
        Ok(())
    }

    fn finish(mut self) -> JsResult<JsString> {
        self.charge()?;
        Ok(self.builder.build())
    }
}

#[cfg(feature = "intl")]
struct LocalizedCaseOutput<'a, 'context> {
    output: &'a mut CaseOutput<'context>,
    error: Option<crate::JsError>,
}

#[cfg(feature = "intl")]
impl std::fmt::Write for LocalizedCaseOutput<'_, '_> {
    fn write_char(&mut self, c: char) -> std::fmt::Result {
        self.output.append_char(c).map_err(|error| {
            self.error = Some(error);
            std::fmt::Error
        })
    }

    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.output.append_str(text).map_err(|error| {
            self.error = Some(error);
            std::fmt::Error
        })
    }
}
