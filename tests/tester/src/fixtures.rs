//! Prepare the pinned Test262 suite without editing tracked tests.
//!
//! An upstream fixture update is a three-way merge of complete Git trees. We
//! require the exact reviewed result, including every test on the main pin.
//! Explicit paths and revisions always run the unmodified suite they name.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    process::Command,
};

use color_eyre::{
    Result,
    eyre::{WrapErr, ensure},
};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

use super::{Config, DEFAULT_TEST262_DIRECTORY, clone_test262, test262_revision};

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub(super) struct Update {
    base: String,
    commit: String,
    tree: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub(super) struct Source {
    #[serde(rename = "u")]
    commit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fixture_update: Option<Update>,
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.commit)?;
        if let Some(update) = &self.fixture_update {
            write!(f, " + {} (tree {})", update.commit, update.tree)?;
        }
        Ok(())
    }
}

pub(super) struct Checkout {
    repository: PathBuf,
    snapshot: Option<(TempDir, Source)>,
}

impl Checkout {
    pub(super) fn prepare(
        config: &Config,
        path: Option<&Path>,
        revision: Option<&str>,
        verbose: u8,
    ) -> Result<Self> {
        let update = config
            .fixture_update
            .as_ref()
            .filter(|_| path.is_none() && revision.is_none());
        let repository = path.unwrap_or_else(|| Path::new(DEFAULT_TEST262_DIRECTORY));
        // A pinned snapshot reads Git objects directly, so an existing checkout
        // can stay on its current revision, even with local edits.
        if path.is_none() && (update.is_none() || !repository.is_dir()) {
            let commit = revision.unwrap_or_else(|| config.commit());
            clone_test262(
                (!matches!(commit, "" | "latest")).then_some(commit),
                verbose,
            )?;
        }
        let repository = repository
            .canonicalize()
            .wrap_err("could not get the Test262 path")?;
        let snapshot = if let Some(update) = update {
            let snapshot = update.materialize(&repository, config.commit())?;
            println!(
                "Test262 {} + fixture update {} (tree {})",
                config.commit(),
                update.commit,
                update.tree
            );
            Some((
                snapshot,
                Source {
                    commit: config.commit().to_owned(),
                    fixture_update: Some(update.clone()),
                },
            ))
        } else {
            None
        };
        Ok(Self {
            repository,
            snapshot,
        })
    }

    pub(super) fn path(&self) -> &Path {
        self.snapshot
            .as_ref()
            .map_or(&self.repository, |(dir, _)| dir.path())
    }

    pub(super) fn source(&self, verbose: u8) -> Result<Source> {
        if let Some((_, source)) = &self.snapshot {
            return Ok(source.clone());
        }
        Ok(Source {
            commit: test262_revision(&self.repository, "HEAD", verbose)?.0,
            fixture_update: None,
        })
    }
}

impl Update {
    fn materialize(&self, repository: &Path, revision: &str) -> Result<TempDir> {
        for id in [revision, &self.base, &self.commit, &self.tree] {
            ensure!(
                id.len() == 40 && id.bytes().all(|c| c.is_ascii_hexdigit()),
                "Test262 fixture updates require full Git object IDs, got {id:?}"
            );
        }

        // A temporary index keeps pending edits, branches and the checkout's
        // index intact. No merge drivers or local conflict resolutions apply.
        let directory = tempfile::tempdir()?;
        let index = directory.path().join(".test262-index");
        let git = |args: &[&str]| {
            let mut command = Command::new("git");
            command
                .current_dir(repository)
                .env("GIT_INDEX_FILE", &index)
                .args(args);
            command
        };
        ensure!(
            repository.join(".git").exists(),
            "No Test262 checkout at {}",
            repository.display()
        );
        for id in [self.commit.as_str(), revision, self.base.as_str()] {
            if !git(&["cat-file", "-e", id]).output()?.status.success() {
                run(git(&[
                    "fetch",
                    "--no-write-fetch-head",
                    "--no-tags",
                    "origin",
                    id,
                ]))?;
            }
        }

        run(git(&["read-tree", revision]))?;
        run(git(&[
            "read-tree",
            "-i",
            "-m",
            "--aggressive",
            &self.base,
            revision,
            &self.commit,
        ]))?;
        let tree = run(git(&["write-tree"]))?;
        ensure!(
            tree.trim() == self.tree,
            "Unexpected Test262 tree {} (expected {}). Review the upstream fixture update.",
            tree.trim(),
            self.tree
        );

        let mut prefix = OsString::from("--prefix=");
        prefix.push(directory.path());
        prefix.push("/");
        let mut checkout = git(&["checkout-index", "--all"]);
        checkout.arg(prefix);
        run(checkout)?;
        Ok(directory)
    }
}

fn run(mut command: Command) -> Result<String> {
    let output = command.output()?;
    ensure!(
        output.status.success(),
        "Test262 {command:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn fixture_updates_keep_newer_tests_and_leave_the_checkout_alone() -> Result<()> {
        let repo = tempfile::tempdir()?;
        let git = |args: &[&str]| {
            let mut command = Command::new("git");
            command.current_dir(repo.path()).args(args);
            run(command).map(|output| output.trim().to_owned())
        };
        let tree = |file: &str, contents: &str| {
            fs::write(repo.path().join(file), contents)?;
            git(&["add", file])?;
            git(&["write-tree"])
        };
        git(&["init", "--quiet", "--object-format=sha1"])?;
        let base = tree("case.js", "before")?;
        let commit = tree("case.js", "after")?;
        let combined = tree("new.js", "new test")?;
        let current = tree("case.js", "before")?;
        let staged = tree("case.js", "staged")?;
        fs::write(repo.path().join("case.js"), "unstaged")?;

        let mut update = Update {
            base,
            commit,
            tree: combined,
        };
        let suite = update.materialize(repo.path(), &current)?;
        assert_eq!(fs::read_to_string(suite.path().join("case.js"))?, "after");
        assert_eq!(fs::read_to_string(suite.path().join("new.js"))?, "new test");

        update.tree.clone_from(&current);
        assert!(update.materialize(repo.path(), &current).is_err());
        assert_eq!(git(&["write-tree"])?, staged);
        assert_eq!(fs::read_to_string(repo.path().join("case.js"))?, "unstaged");
        Ok(())
    }

    #[test]
    fn explicit_paths_are_never_overlaid() -> Result<()> {
        let config = toml::from_str::<Config>(include_str!("../../../test262_config.toml"))?;
        let directory = tempfile::tempdir()?;
        let checkout = Checkout::prepare(&config, Some(directory.path()), None, 0)?;
        assert_eq!(checkout.path(), directory.path().canonicalize()?);
        Ok(())
    }
}
