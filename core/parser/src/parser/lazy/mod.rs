//! Lazy parsing: skipping the bodies of nested functions.
//!
//! Most functions in a page's scripts are never called. With lazy parsing
//! on, the parser scans the body of a nested function with
//! [`scan_function_body`] instead of parsing it, and returns a
//! [`SkippedFunctionBody`]. The engine parses that body when the function is
//! first called, with [`parse_skipped_function_body`].
//!
//! The scan finds no syntax errors, but a script with an error in a skipped
//! body must still fail to parse. Worker threads therefore parse every skipped
//! body fully, each with its own interner, while the parser goes on with the
//! rest of the script. [`LazyState::finish`] waits for them.
//!
//! Some early errors of the code around a function look into its body:
//! `super`, `new.target` and `arguments` through arrow functions, and private
//! names through every function. The scan answers those with flags that may
//! be set when the body does not need them. Where that could report an error
//! that a full parse would not, the body is parsed at once instead of skipped.

use crate::{
    Error,
    lexer::{Error as LexError, TokenKind},
    parser::{
        Cursor, ParseResult, TokenParser,
        body_scan::{BodyScanFlags, scan_function_body},
        function::FunctionStatementList,
        name_in_lexically_declared_names,
    },
    source::{ReadChar, UTF8SliceInput, UTF16Input},
};
use boa_ast::{
    Position, PositionGroup, Punctuator, Spanned,
    function::{
        FormalParameterList, FunctionBody, LazyParse, SkippedBodyFlags, SkippedFunctionBody,
    },
    operations::{ContainsSymbol, bound_names, contains, lexically_declared_names},
};
use boa_interner::{Interner, Sym};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::{Arc, Mutex, mpsc},
    thread::JoinHandle,
};

#[cfg(test)]
mod tests;

/// The kind of function whose body is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::parser) enum LazyKind {
    /// A function declaration, a method, a getter or a setter.
    Declaration,

    /// A function expression. A function expression followed by `(` is
    /// called at once, so its body is parsed at once.
    Expression,

    /// An arrow function. The early errors of the code around an arrow
    /// function look into its body for `super`, `new.target` and
    /// `arguments`, so a body that may have one of them is parsed at once.
    Arrow,
}

/// A check for `super` in a function body.
#[derive(Debug, Clone, Copy)]
struct SuperCheck {
    /// Only `super(...)` is an error, as in a method.
    calls_only: bool,
    message: &'static str,
    /// Where the error is. `None` is the start of the body.
    position: Option<Position>,
}

/// The early errors of a function that need the statements of its body.
///
/// The parser of each kind of function builds this before it parses the
/// body. [`Self::run`] checks a parsed body. A skipped body is checked by the
/// worker that parses it, with the same checks.
#[derive(Debug, Clone, Default)]
pub(in crate::parser) struct BodyChecks {
    /// The names of the parameters, which the body must not declare
    /// lexically, and where the error is.
    parameter_names: Option<(Vec<Sym>, Position)>,
    super_check: Option<SuperCheck>,
}

impl BodyChecks {
    /// Checks that the body declares none of the names of `parameters`
    /// lexically.
    pub(in crate::parser) fn parameter_names(
        mut self,
        parameters: &FormalParameterList,
        position: Position,
    ) -> Self {
        self.parameter_names = Some((bound_names(parameters), position));
        self
    }

    /// Checks that the body has no `super`, with the error at `position`.
    pub(in crate::parser) const fn no_super(
        mut self,
        message: &'static str,
        position: Position,
    ) -> Self {
        self.super_check = Some(SuperCheck {
            calls_only: false,
            message,
            position: Some(position),
        });
        self
    }

    /// Checks that the body has no `super(...)`. The error is at `position`,
    /// or at the start of the body if `position` is `None`.
    pub(in crate::parser) const fn no_super_call(
        mut self,
        message: &'static str,
        position: Option<Position>,
    ) -> Self {
        self.super_check = Some(SuperCheck {
            calls_only: true,
            message,
            position,
        });
        self
    }

    /// Checks a parsed body. Does nothing for a skipped body, which the
    /// worker that parses it checks.
    ///
    /// `saw_super` is `false` if the source has no `super` keyword, which
    /// saves the search for it.
    pub(in crate::parser) fn run(
        &self,
        body: &FunctionBody,
        saw_super: bool,
        interner: &Interner,
    ) -> ParseResult<()> {
        if body.is_skipped() {
            return Ok(());
        }

        if let Some((names, position)) = &self.parameter_names {
            name_in_lexically_declared_names(
                names,
                &lexically_declared_names(body),
                *position,
                interner,
            )?;
        }

        if let Some(check) = self.super_check
            && saw_super
        {
            let symbol = if check.calls_only {
                ContainsSymbol::SuperCall
            } else {
                ContainsSymbol::Super
            };
            if contains(body, symbol) {
                return Err(Error::lex(LexError::Syntax(
                    check.message.into(),
                    check.position.unwrap_or_else(|| body.span().start()),
                )));
            }
        }

        Ok(())
    }

    /// Returns these checks with the names as strings, for a worker with
    /// another interner.
    fn to_job(&self, interner: &Interner) -> JobChecks {
        JobChecks {
            parameter_names: self.parameter_names.as_ref().map(|(names, position)| {
                let names = names
                    .iter()
                    .map(|name| interner.resolve_expect(*name).to_string())
                    .collect();
                (names, *position)
            }),
            super_check: self.super_check,
        }
    }
}

/// [`BodyChecks`] with the names as strings.
#[derive(Debug)]
struct JobChecks {
    parameter_names: Option<(Vec<String>, Position)>,
    super_check: Option<SuperCheck>,
}

impl JobChecks {
    fn into_checks(self, interner: &mut Interner) -> BodyChecks {
        BodyChecks {
            parameter_names: self.parameter_names.map(|(names, position)| {
                let names = names
                    .iter()
                    .map(|name| interner.get_or_intern(name.as_str()))
                    .collect();
                (names, position)
            }),
            super_check: self.super_check,
        }
    }
}

/// Parses the function body that starts at the next token, or skips it.
///
/// The body is skipped if lazy parsing is on, `called_at_once` is `false`,
/// and nothing after the `{` was lexed yet. A skipped body gets a validation
/// job with `checks`. After this, the caller runs `checks` on the body.
pub(in crate::parser) fn parse_function_body<R: ReadChar>(
    cursor: &mut Cursor<R>,
    interner: &mut Interner,
    parser: FunctionStatementList,
    kind: LazyKind,
    called_at_once: bool,
    checks: &BodyChecks,
) -> ParseResult<FunctionBody> {
    if !called_at_once
        && let Some(lazy) = cursor.lazy().cloned()
        && cursor.nothing_buffered_after_open_block()
        && let Some(token) = cursor.peek(0, interner)?
        && token.kind() == &TokenKind::Punctuator(Punctuator::OpenBlock)
    {
        let start = PositionGroup::new(token.span().start(), token.linear_span().start());
        return skip_function_body(cursor, interner, &parser, kind, checks, start, &lazy);
    }
    parser.parse(cursor, interner)
}

/// Scans the body that starts at `start`, then either returns it as a
/// skipped body, or parses it from the source text if it cannot be skipped.
fn skip_function_body<R: ReadChar>(
    cursor: &mut Cursor<R>,
    interner: &mut Interner,
    parser: &FunctionStatementList,
    kind: LazyKind,
    checks: &BodyChecks,
    start: PositionGroup,
    lazy: &Rc<LazyState>,
) -> ParseResult<FunctionBody> {
    let mut parse = LazyParse {
        allow_yield: parser.allow_yield(),
        allow_await: parser.allow_await(),
        strict: cursor.strict(),
        module: cursor.module(),
        parser_identifier: cursor.identifier(),
        tagged_template_base: 0,
        tagged_templates: 0,
    };

    let scan = scan_function_body(cursor, interner)?;
    let flags = scan.flags();
    let end = PositionGroup::new(scan.end(), scan.linear_end());

    let parse_now = match kind {
        LazyKind::Declaration => false,
        LazyKind::Expression => {
            cursor.set_goal(crate::lexer::InputElement::Div);
            cursor
                .peek(0, interner)?
                .is_some_and(|token| token.kind() == &TokenKind::Punctuator(Punctuator::OpenParen))
        }
        LazyKind::Arrow => flags.intersects(
            BodyScanFlags::SUPER | BodyScanFlags::NEW_TARGET | BodyScanFlags::ARGUMENTS,
        ),
    } || (flags.contains(BodyScanFlags::CLASS) && !scan.private_names().is_empty());

    if parse_now {
        let text = cursor
            .source_between(start.linear_position(), end.linear_position())
            .to_vec();
        // The body numbers its tagged templates on from this parser.
        let limit = cursor.tagged_templates_limit();
        parse.tagged_template_base = cursor.tagged_templates_count();
        parse.tagged_templates = limit.saturating_sub(parse.tagged_template_base);
        let (body, tagged_templates) =
            parse_body_text(&text, start, parse, Some(lazy.clone()), interner)?;
        cursor.set_tagged_templates(tagged_templates, limit);
        return Ok(body);
    }

    parse.tagged_templates = scan.tagged_templates();
    parse.tagged_template_base = cursor.reserve_tagged_templates(parse.tagged_templates);

    if let Some(validator) = &lazy.validator {
        let text = cursor
            .source_between(start.linear_position(), end.linear_position())
            .to_vec();
        validator.borrow_mut().push(Job {
            text,
            start,
            parse,
            checks: checks.to_job(interner),
        });
    }

    let mut skipped_flags = SkippedBodyFlags::empty();
    for (from, to) in [
        (BodyScanFlags::STRICT, SkippedBodyFlags::STRICT),
        (BodyScanFlags::DIRECT_EVAL, SkippedBodyFlags::DIRECT_EVAL),
        (BodyScanFlags::THIS, SkippedBodyFlags::THIS),
        (BodyScanFlags::SUPER, SkippedBodyFlags::SUPER),
        (BodyScanFlags::NEW_TARGET, SkippedBodyFlags::NEW_TARGET),
        (BodyScanFlags::ARGUMENTS, SkippedBodyFlags::ARGUMENTS),
    ] {
        skipped_flags.set(to, flags.contains(from));
    }
    let (identifiers, private_names) = scan.into_names();
    Ok(FunctionBody::new_skipped(SkippedFunctionBody::new(
        start,
        end,
        identifiers.into_boxed_slice(),
        private_names.into_boxed_slice(),
        skipped_flags,
        parse,
    )))
}

/// Parses a function body from its source text, from its `{` to its `}`.
///
/// `start` is the position of the `{` in the whole source text, so that the
/// positions in the body are the ones the parser of the whole text gives.
/// With `lazy`, the bodies of functions nested in this one are skipped.
///
/// Also returns the number of the tagged template after the last one in the
/// body.
fn parse_body_text(
    text: &[u16],
    start: PositionGroup,
    parse: LazyParse,
    lazy: Option<Rc<LazyState>>,
    interner: &mut Interner,
) -> ParseResult<(FunctionBody, u32)> {
    // The lexer is fastest on UTF-8. Text with an unpaired surrogate cannot
    // be UTF-8, and is lexed as UTF-16.
    if let Ok(utf8) = String::from_utf16(text) {
        parse_body_from(
            UTF8SliceInput::new(utf8.as_bytes()),
            start,
            parse,
            lazy,
            interner,
        )
    } else {
        parse_body_from(UTF16Input::new(text), start, parse, lazy, interner)
    }
}

fn parse_body_from<R: ReadChar>(
    reader: R,
    start: PositionGroup,
    parse: LazyParse,
    lazy: Option<Rc<LazyState>>,
    interner: &mut Interner,
) -> ParseResult<(FunctionBody, u32)> {
    let mut cursor = Cursor::new(reader);
    cursor.set_start(start);
    if parse.module {
        cursor.set_module();
    }
    cursor.set_strict(parse.strict);
    cursor.set_identifier(parse.parser_identifier);
    cursor.set_tagged_templates(
        parse.tagged_template_base,
        parse
            .tagged_template_base
            .saturating_add(parse.tagged_templates),
    );
    cursor.set_lazy(lazy);
    let body = FunctionStatementList::new(parse.allow_yield, parse.allow_await, "function body")
        .parse(&mut cursor, interner)?;
    if let Some(token) = cursor.peek(0, interner)? {
        return Err(Error::unexpected(
            token.to_string(interner),
            token.span(),
            "end of function body",
        ));
    }
    Ok((body, cursor.tagged_templates_count()))
}

/// Parses a function body that a parser skipped, from the source text of the
/// whole script or module.
///
/// The positions in the body are the ones the parser of the whole text gives.
/// With `lazy_functions`, the bodies of the functions nested in this one are
/// skipped again. Those are not validated, because the parse of this body
/// before the script ran validated them.
///
/// # Errors
///
/// Returns an error if the body does not parse, which cannot happen for a
/// body of a script or module that parsed.
pub fn parse_skipped_function_body(
    source_text: &[u16],
    skipped: &SkippedFunctionBody,
    lazy_functions: bool,
    interner: &mut Interner,
) -> ParseResult<FunctionBody> {
    let text = &source_text
        [skipped.start().linear_position().pos()..skipped.end().linear_position().pos()];
    let lazy = lazy_functions.then(|| Rc::new(LazyState::without_validation()));
    parse_body_text(text, skipped.start(), skipped.lazy_parse(), lazy, interner)
        .map(|(body, _)| body)
}

/// The state of lazy parsing, shared by the parsers of one script or module.
#[derive(Debug)]
pub(crate) struct LazyState {
    validator: Option<RefCell<Validator>>,
}

impl LazyState {
    /// Lazy parsing that validates every skipped body.
    pub(crate) fn validating() -> Self {
        Self {
            validator: Some(RefCell::new(Validator::default())),
        }
    }

    /// Lazy parsing of code that was validated before.
    pub(crate) const fn without_validation() -> Self {
        Self { validator: None }
    }

    /// Waits until every skipped body is validated, and returns the error of
    /// the first body that has one.
    pub(crate) fn finish(&self) -> ParseResult<()> {
        match &self.validator {
            Some(validator) => validator.borrow_mut().finish(),
            None => Ok(()),
        }
    }
}

/// A skipped body to validate.
#[derive(Debug)]
struct Job {
    text: Vec<u16>,
    start: PositionGroup,
    parse: LazyParse,
    checks: JobChecks,
}

impl Job {
    fn validate(self) -> ParseResult<()> {
        let mut interner = Interner::default();
        let (body, _) = parse_body_text(&self.text, self.start, self.parse, None, &mut interner)?;
        self.checks
            .into_checks(&mut interner)
            .run(&body, true, &interner)
    }
}

/// The amount of skipped source text, in UTF-16 code units, for which one
/// more worker is started.
const CODE_UNITS_PER_WORKER: usize = 64 * 1024;

/// The most workers one script or module starts.
const MAX_WORKERS: usize = 4;

/// The queue of numbered jobs, shared by the workers.
type Jobs = Arc<Mutex<mpsc::Receiver<(usize, Job)>>>;

/// The errors the workers found, with the number of their job.
type Errors = mpsc::Receiver<(usize, Error)>;

/// Validates skipped bodies on worker threads.
///
/// Jobs are numbered in the order the bodies appear in the source. If no
/// thread can be started, as on targets without threads, the jobs run on
/// this thread in [`Self::finish`].
#[derive(Debug, Default)]
struct Validator {
    queue: Option<mpsc::Sender<(usize, Job)>>,
    jobs: Option<Jobs>,
    errors: Option<(mpsc::Sender<(usize, Error)>, Errors)>,
    workers: Vec<JoinHandle<()>>,
    /// Jobs to run on this thread, because no worker could be started.
    local: Vec<(usize, Job)>,
    count: usize,
    queued_code_units: usize,
    /// The most workers to start, once known.
    max_workers: Option<usize>,
}

impl Validator {
    fn push(&mut self, job: Job) {
        let index = self.count;
        self.count += 1;
        self.queued_code_units += job.text.len();

        let max_workers = *self.max_workers.get_or_insert_with(max_workers);
        let wanted = (self.queued_code_units / CODE_UNITS_PER_WORKER + 1).min(max_workers);
        if !self.local.is_empty() || (self.workers.len() < wanted && !self.start_worker()) {
            self.local.push((index, job));
            return;
        }
        if let Some(queue) = &self.queue
            && let Err(mpsc::SendError((index, job))) = queue.send((index, job))
        {
            self.local.push((index, job));
        }
    }

    /// Starts one more worker. Returns `false` if no thread could be started.
    fn start_worker(&mut self) -> bool {
        if self.queue.is_none() {
            let (sender, receiver) = mpsc::channel();
            self.queue = Some(sender);
            self.jobs = Some(Arc::new(Mutex::new(receiver)));
            self.errors = Some(mpsc::channel());
        }
        let (Some(jobs), Some((errors, _))) = (&self.jobs, &self.errors) else {
            return false;
        };
        let jobs = jobs.clone();
        let errors = errors.clone();
        let worker = std::thread::Builder::new()
            .name("boa lazy body validation".to_owned())
            .spawn(move || {
                loop {
                    let next = match jobs.lock() {
                        Ok(jobs) => jobs.recv(),
                        Err(_) => return,
                    };
                    let Ok((index, job)) = next else {
                        return;
                    };
                    if let Err(error) = job.validate() {
                        drop(errors.send((index, error)));
                    }
                }
            });
        match worker {
            Ok(worker) => {
                self.workers.push(worker);
                true
            }
            Err(_) => false,
        }
    }

    fn finish(&mut self) -> ParseResult<()> {
        let mut first: Option<(usize, Error)> = None;
        let mut keep_first = |index: usize, error: Error| {
            if first.as_ref().is_none_or(|(first, _)| index < *first) {
                first = Some((index, error));
            }
        };

        for (index, job) in std::mem::take(&mut self.local) {
            if let Err(error) = job.validate() {
                keep_first(index, error);
            }
        }

        // Closing the queue ends each worker once the queue is empty.
        self.queue = None;
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                return Err(Error::general(
                    "a worker that validates function bodies panicked",
                    Position::new(1, 1),
                ));
            }
        }
        if let Some((_, errors)) = self.errors.take() {
            for (index, error) in errors.try_iter() {
                keep_first(index, error);
            }
        }
        self.jobs = None;
        self.count = 0;
        self.queued_code_units = 0;

        match first {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }
}

fn max_workers() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |threads| threads.get().saturating_sub(1))
        .clamp(1, MAX_WORKERS)
}
