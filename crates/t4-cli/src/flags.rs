//! Shared flag parsing: hand-rolled, zero-dependency, strict.
//!
//! Every subcommand declares the flags it accepts (booleans and
//! value-taking keys). Anything else is a hard error: a typo such as
//! `--assistant-only` (for `--assistant-only-loss`) used to be swallowed as
//! a value flag, silently consuming the next argument and running the job
//! with default settings. Silent misconfiguration is worse than a refusal.

/// Parsed flags: `--key value` / `--key=value` / boolean `--key`.
#[derive(Debug, Default)]
pub struct Flags {
    command: String,
    values: Vec<(String, String)>,
    bools: Vec<String>,
    positionals: Vec<String>,
}

impl Flags {
    /// Parse `args` for `command`, accepting exactly `bool_keys` (no value)
    /// and `value_keys` (`--key value` or `--key=value`). Unknown flags,
    /// missing values and stray positionals are errors.
    pub fn parse(
        args: &[String],
        command: &str,
        bool_keys: &[&str],
        value_keys: &[&str],
    ) -> Result<Flags, String> {
        let mut f = Flags {
            command: command.to_string(),
            ..Flags::default()
        };
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if let Some(kv) = a.strip_prefix("--") {
                if let Some((k, v)) = kv.split_once('=') {
                    if bool_keys.contains(&k) {
                        return Err(format!(
                            "flag --{k} is a boolean and takes no value (got '={v}') \
                             (see `t4 {command} --help`)"
                        ));
                    }
                    if !value_keys.contains(&k) {
                        return Err(unknown(k, command));
                    }
                    f.values.push((k.to_string(), v.to_string()));
                } else if bool_keys.contains(&kv) {
                    f.bools.push(kv.to_string());
                } else if value_keys.contains(&kv) {
                    let v = args.get(i + 1).ok_or_else(|| {
                        format!("flag --{kv} needs a value (see `t4 {command} --help`)")
                    })?;
                    if v.starts_with("--") {
                        return Err(format!(
                            "flag --{kv} needs a value, got '{v}' (see `t4 {command} --help`)"
                        ));
                    }
                    f.values.push((kv.to_string(), v.clone()));
                    i += 1;
                } else {
                    return Err(unknown(kv, command));
                }
            } else {
                f.positionals.push(a.clone());
            }
            i += 1;
        }
        if let Some(p) = f.positionals.first() {
            return Err(format!(
                "unexpected positional argument '{p}' for `t4 {command}` — every input is a \
                 flag (see `t4 {command} --help`)"
            ));
        }
        Ok(f)
    }

    /// The value of `--key`, if given.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.values
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// The value, or the error text for a required flag.
    pub fn req(&self, key: &str) -> Result<&str, String> {
        self.get(key).ok_or_else(|| {
            format!(
                "missing required flag --{key} (see `t4 {} --help`)",
                self.command
            )
        })
    }

    /// Whether the boolean flag `--key` is present.
    pub fn flag(&self, key: &str) -> bool {
        self.bools.iter().any(|b| b == key)
    }

    /// `--key` parsed as usize.
    pub fn usize_or(&self, key: &str, default: usize) -> Result<usize, String> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v
                .parse::<usize>()
                .map_err(|_| format!("--{key} expects an integer, got '{v}'")),
        }
    }

    /// `--key` parsed as f64.
    pub fn f64_or(&self, key: &str, default: f64) -> Result<f64, String> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v
                .parse::<f64>()
                .map_err(|_| format!("--{key} expects a number, got '{v}'")),
        }
    }
}

fn unknown(key: &str, command: &str) -> String {
    format!("unknown flag --{key} for `t4 {command}` (see `t4 {command} --help`)")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_values_bools_and_equals_form() {
        let f = Flags::parse(
            &args(&["--lr", "1e-3", "--packing", "--out=x", "--lr", "2e-3"]),
            "train",
            &["packing"],
            &["lr", "out"],
        )
        .unwrap();
        assert_eq!(f.get("lr"), Some("2e-3")); // last wins
        assert_eq!(f.get("out"), Some("x"));
        assert!(f.flag("packing"));
    }

    #[test]
    fn unknown_flag_is_an_error_not_a_value_flag() {
        // The regression: `--assistant-only` is not a train flag. It used to
        // consume `--epochs` as its value and train with default epochs.
        let e = Flags::parse(
            &args(&["--assistant-only", "--epochs", "1"]),
            "train",
            &["assistant-only-loss"],
            &["epochs"],
        )
        .unwrap_err();
        assert!(e.contains("unknown flag --assistant-only"), "{e}");
        assert!(e.contains("t4 train --help"), "{e}");
    }

    #[test]
    fn missing_and_dashed_values_are_errors() {
        let e = Flags::parse(&args(&["--epochs"]), "train", &[], &["epochs"]).unwrap_err();
        assert!(e.contains("needs a value"), "{e}");
        let e = Flags::parse(
            &args(&["--epochs", "--lr", "1"]),
            "train",
            &[],
            &["epochs", "lr"],
        )
        .unwrap_err();
        assert!(e.contains("needs a value"), "{e}");
    }

    #[test]
    fn bool_flag_with_equals_is_rejected() {
        let e = Flags::parse(&args(&["--packing=true"]), "train", &["packing"], &[]).unwrap_err();
        assert!(e.contains("--packing is a boolean"), "{e}");
        assert!(e.contains("t4 train --help"), "{e}");
    }

    #[test]
    fn required_flag_error_names_the_command() {
        let f = Flags::parse(&args(&[]), "train", &[], &["model"]).unwrap();
        let e = f.req("model").unwrap_err();
        assert!(e.contains("missing required flag --model"), "{e}");
        assert!(e.contains("t4 train --help"), "{e}");
    }

    #[test]
    fn positional_is_rejected() {
        let e = Flags::parse(&args(&["data.jsonl"]), "train", &[], &["data"]).unwrap_err();
        assert!(e.contains("unexpected positional"), "{e}");
    }

    #[test]
    fn typed_parsing_errors_name_the_flag() {
        let f = Flags::parse(&args(&["--epochs", "many"]), "train", &[], &["epochs"]).unwrap();
        let e = f.usize_or("epochs", 3).unwrap_err();
        assert!(e.contains("--epochs expects an integer"), "{e}");
    }
}
