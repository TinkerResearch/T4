//! Shared flag parsing: hand-rolled, zero-dependency, strict.

/// Parsed flags: `--key value` / `--key=value` / boolean `--key`.
#[derive(Debug, Default)]
pub struct Flags {
    values: Vec<(String, String)>,
    bools: Vec<String>,
    positionals: Vec<String>,
}

impl Flags {
    /// Parse; errors on a dangling `--key` with no value when one is
    /// required (callers decide which keys are booleans).
    pub fn parse(args: &[String], bool_keys: &[&str]) -> Result<Flags, String> {
        let mut f = Flags::default();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if let Some(kv) = a.strip_prefix("--") {
                if let Some((k, v)) = kv.split_once('=') {
                    f.values.push((k.to_string(), v.to_string()));
                } else if bool_keys.contains(&kv) {
                    f.bools.push(kv.to_string());
                } else {
                    // A value flag: consume the next argument.
                    let v = args.get(i + 1).ok_or_else(|| {
                        format!("flag --{kv} needs a value (or is unknown; see --help)")
                    })?;
                    f.values.push((kv.to_string(), v.clone()));
                    i += 1;
                }
            } else {
                f.positionals.push(a.clone());
            }
            i += 1;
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
        self.get(key)
            .ok_or_else(|| format!("missing required flag --{key} (see t4 {} --help)", ""))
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
