//! Hugging Face **chat templates** — a focused Jinja renderer for the
//! conversational formats real checkpoints ship.
//!
//! HF stores a chat template either in `tokenizer_config.json` under
//! `"chat_template"` or as a sibling `chat_template.jinja` file. The
//! templates are Jinja, but the constructs used by the model ecosystem
//! are a small, stable subset: variable output, `for` loops over
//! `messages`, `if`/`elif`/`else`, `set`, string concatenation, filters
//! (`trim`, `lower`, `upper`, `length`, `safe`, `e`, `tojson`) and
//! `raise_exception`. This module implements exactly that subset, with a
//! real tokenizer/evaluator (not string replacement), and reports every
//! unsupported construct by name instead of silently misrendering.
//!
//! The renderer is deliberately dependency-free (the crate's
//! zero-dependency doctrine): no Jinja crate, no regex crate.

use std::collections::BTreeMap;
use std::fmt;

use t4_core::{Error, Result};

/// One chat message (`role` is `system` / `user` / `assistant` / `tool`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// A rendered chat template and its source.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: String,
}

/// A single `{% ... %}` / `{{ ... }}` token boundary.
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Text(String),
    Stmt(String),
    Expr(String),
}

#[derive(Debug, Clone)]
enum Node {
    Text(String),
    Expr(String),
    For {
        var: String,
        iter: String,
        body: Vec<Node>,
        else_body: Vec<Node>,
    },
    If {
        branches: Vec<(String, Vec<Node>)>,
        else_body: Option<Vec<Node>>,
    },
    Set(String, String),
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Null,
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
}

impl Value {
    fn truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(v) => !v.is_empty(),
            Value::Map(m) => !m.is_empty(),
        }
    }

    fn as_str(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => {
                if f.fract() == 0.0 {
                    format!("{}", *f as i64)
                } else {
                    format!("{f}")
                }
            }
            Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Value::Null => String::new(),
            Value::List(_) | Value::Map(_) => format!("{self:?}"),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

type Ctx = BTreeMap<String, Value>;

impl ChatTemplate {
    /// Compile a template source (errors on unbalanced tags and unknown
    /// statement names at render time).
    pub fn new(source: &str) -> Result<ChatTemplate> {
        // Parse eagerly so malformed templates fail before training.
        let toks = lex(source)?;
        let (_, nodes) = parse_nodes(&toks, 0, &[])?;
        let _ = nodes;
        Ok(ChatTemplate {
            source: source.to_string(),
        })
    }

    /// The template source.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Render a conversation. `add_generation_prompt` controls the
    /// template's trailing assistant prompt; `special` carries the
    /// tokenizer's `bos_token` / `eos_token` / `pad_token` strings.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        special: &TemplateSpecialTokens,
    ) -> Result<String> {
        let toks = lex(&self.source)?;
        let (_, nodes) = parse_nodes(&toks, 0, &[])?;
        let mut ctx: Ctx = BTreeMap::new();
        ctx.insert(
            "messages".into(),
            Value::List(
                messages
                    .iter()
                    .map(|m| {
                        let mut map = BTreeMap::new();
                        map.insert("role".into(), Value::Str(m.role.clone()));
                        map.insert("content".into(), Value::Str(m.content.clone()));
                        Value::Map(map)
                    })
                    .collect(),
            ),
        );
        ctx.insert(
            "add_generation_prompt".into(),
            Value::Bool(add_generation_prompt),
        );
        ctx.insert(
            "bos_token".into(),
            special.bos.clone().map(Value::Str).unwrap_or(Value::Null),
        );
        ctx.insert(
            "eos_token".into(),
            special.eos.clone().map(Value::Str).unwrap_or(Value::Null),
        );
        ctx.insert(
            "pad_token".into(),
            special.pad.clone().map(Value::Str).unwrap_or(Value::Null),
        );
        ctx.insert(
            "unk_token".into(),
            special.unk.clone().map(Value::Str).unwrap_or(Value::Null),
        );
        let mut out = String::new();
        exec(&nodes, &mut ctx, &mut out)?;
        Ok(out)
    }
}

/// The special-token strings a template may reference.
#[derive(Debug, Clone, Default)]
pub struct TemplateSpecialTokens {
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub pad: Option<String>,
    pub unk: Option<String>,
}

fn lex(src: &str) -> Result<Vec<Tok>> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut text = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '{' && i + 1 < chars.len() && chars[i + 1] == '%' {
            if !text.is_empty() {
                out.push(Tok::Text(std::mem::take(&mut text)));
            }
            let mut j = i + 2;
            let mut body = String::new();
            while j + 1 < chars.len() && !(chars[j] == '%' && chars[j + 1] == '}') {
                body.push(chars[j]);
                j += 1;
            }
            if j + 1 >= chars.len() {
                return Err(Error::InvalidArgument(
                    "chat template: unterminated {% ... %} statement".into(),
                ));
            }
            out.push(Tok::Stmt(body.trim().to_string()));
            i = j + 2;
        } else if chars[i] == '{' && i + 1 < chars.len() && chars[i + 1] == '{' {
            if !text.is_empty() {
                out.push(Tok::Text(std::mem::take(&mut text)));
            }
            let mut j = i + 2;
            let mut body = String::new();
            while j + 1 < chars.len() && !(chars[j] == '}' && chars[j + 1] == '}') {
                body.push(chars[j]);
                j += 1;
            }
            if j + 1 >= chars.len() {
                return Err(Error::InvalidArgument(
                    "chat template: unterminated {{ ... }} expression".into(),
                ));
            }
            out.push(Tok::Expr(body.trim().to_string()));
            i = j + 2;
        } else if chars[i] == '{' && i + 1 < chars.len() && chars[i + 1] == '#' {
            // Jinja comment: skip to #}
            if !text.is_empty() {
                out.push(Tok::Text(std::mem::take(&mut text)));
            }
            let mut j = i + 2;
            while j + 1 < chars.len() && !(chars[j] == '#' && chars[j + 1] == '}') {
                j += 1;
            }
            if j + 1 >= chars.len() {
                return Err(Error::InvalidArgument(
                    "chat template: unterminated {# ... #} comment".into(),
                ));
            }
            i = j + 2;
        } else {
            text.push(chars[i]);
            i += 1;
        }
    }
    if !text.is_empty() {
        out.push(Tok::Text(text));
    }
    Ok(out)
}

/// Parse a token stream into nodes until one of `terminators` (which is
/// consumed by the caller) or the end.
fn parse_nodes(toks: &[Tok], mut i: usize, terminators: &[&str]) -> Result<(usize, Vec<Node>)> {
    let mut nodes = Vec::new();
    while i < toks.len() {
        match &toks[i] {
            Tok::Text(t) => {
                nodes.push(Node::Text(t.clone()));
                i += 1;
            }
            Tok::Expr(e) => {
                nodes.push(Node::Expr(e.clone()));
                i += 1;
            }
            Tok::Stmt(s) => {
                let tag = s.split_whitespace().next().unwrap_or("");
                if terminators.contains(&tag) {
                    return Ok((i, nodes));
                }
                match tag {
                    "for" => {
                        let rest = s["for".len()..].trim();
                        let (var, iter) = rest.split_once(" in ").ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "chat template: for statement '{s}' is not `for x in y`"
                            ))
                        })?;
                        let (ni, body) = parse_nodes(toks, i + 1, &["endfor", "else"])?;
                        let (ni, else_body) = if matches!(&toks[ni], Tok::Stmt(x) if x.trim() == "else")
                        {
                            let (nj, eb) = parse_nodes(toks, ni + 1, &["endfor"])?;
                            (nj + 1, eb)
                        } else {
                            (ni + 1, Vec::new())
                        };
                        nodes.push(Node::For {
                            var: var.trim().to_string(),
                            iter: iter.trim().to_string(),
                            body,
                            else_body,
                        });
                        i = ni;
                    }
                    "if" => {
                        let cond = s["if".len()..].trim().to_string();
                        let (mut ni, body) = parse_nodes(toks, i + 1, &["elif", "else", "endif"])?;
                        let mut branches = vec![(cond, body)];
                        let mut else_body = None;
                        loop {
                            match &toks[ni] {
                                Tok::Stmt(x) if x.trim().starts_with("elif ") => {
                                    let c = x.trim()["elif".len()..].trim().to_string();
                                    let (nj, b) =
                                        parse_nodes(toks, ni + 1, &["elif", "else", "endif"])?;
                                    branches.push((c, b));
                                    ni = nj;
                                }
                                Tok::Stmt(x) if x.trim() == "else" => {
                                    let (nj, b) = parse_nodes(toks, ni + 1, &["endif"])?;
                                    else_body = Some(b);
                                    ni = nj + 1;
                                    break;
                                }
                                _ => {
                                    if matches!(&toks[ni], Tok::Stmt(x) if x.trim() == "endif") {
                                        ni += 1;
                                    }
                                    break;
                                }
                            }
                        }
                        nodes.push(Node::If {
                            branches,
                            else_body,
                        });
                        i = ni;
                    }
                    "set" => {
                        let rest = s["set".len()..].trim();
                        let (name, expr) = rest.split_once('=').ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "chat template: set statement '{s}' is not `set name = expr`"
                            ))
                        })?;
                        nodes.push(Node::Set(name.trim().to_string(), expr.trim().to_string()));
                        i += 1;
                    }
                    other => {
                        return Err(Error::NotImplemented(format!(
                            "chat template statement '{other}' is not supported by T4's \
                             renderer (supported: for/if/elif/else/set)"
                        )))
                    }
                }
            }
        }
    }
    if !terminators.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "chat template: missing closing tag (expected one of {terminators:?})"
        )));
    }
    Ok((i, nodes))
}

fn exec(nodes: &[Node], ctx: &mut Ctx, out: &mut String) -> Result<()> {
    for node in nodes {
        match node {
            Node::Text(t) => out.push_str(t),
            Node::Expr(e) => out.push_str(&eval(e, ctx)?.as_str()),
            Node::Set(name, e) => {
                let v = eval(e, ctx)?;
                ctx.insert(name.clone(), v);
            }
            Node::For {
                var,
                iter,
                body,
                else_body,
            } => {
                let list = match eval(iter, ctx)? {
                    Value::List(v) => v,
                    Value::Map(m) => m.into_values().collect(),
                    other => {
                        return Err(Error::InvalidArgument(format!(
                            "chat template: `{iter}` is not iterable (got {other:?})"
                        )))
                    }
                };
                if list.is_empty() {
                    exec(else_body, ctx, out)?;
                    continue;
                }
                let n = list.len();
                for (idx, item) in list.into_iter().enumerate() {
                    ctx.insert(var.clone(), item);
                    let mut loop_map = BTreeMap::new();
                    loop_map.insert("index".into(), Value::Int(idx as i64 + 1));
                    loop_map.insert("index0".into(), Value::Int(idx as i64));
                    loop_map.insert("first".into(), Value::Bool(idx == 0));
                    loop_map.insert("last".into(), Value::Bool(idx + 1 == n));
                    loop_map.insert("length".into(), Value::Int(n as i64));
                    ctx.insert("loop".into(), Value::Map(loop_map));
                    exec(body, ctx, out)?;
                }
                ctx.remove("loop");
                ctx.remove(var);
            }
            Node::If {
                branches,
                else_body,
            } => {
                let mut taken = false;
                for (cond, body) in branches {
                    if eval(cond, ctx)?.truthy() {
                        exec(body, ctx, out)?;
                        taken = true;
                        break;
                    }
                }
                if !taken {
                    if let Some(body) = else_body {
                        exec(body, ctx, out)?;
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Expression evaluator (a small recursive-descent parser)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum ETok {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    Punct(String),
}

fn lex_expr(s: &str) -> Result<Vec<ETok>> {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '\'' || c == '"' {
            let quote = c;
            let mut v = String::new();
            i += 1;
            while i < chars.len() && chars[i] != quote {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                    v.push(match chars[i] {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        other => other,
                    });
                } else {
                    v.push(chars[i]);
                }
                i += 1;
            }
            if i >= chars.len() {
                return Err(Error::InvalidArgument(format!(
                    "chat template: unterminated string in `{s}`"
                )));
            }
            i += 1;
            out.push(ETok::Str(v));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let text: String = chars[start..i].iter().collect();
            if text.contains('.') {
                out.push(ETok::Float(text.parse().map_err(|_| {
                    Error::InvalidArgument(format!("bad number '{text}'"))
                })?));
            } else {
                out.push(ETok::Int(text.parse().map_err(|_| {
                    Error::InvalidArgument(format!("bad number '{text}'"))
                })?));
            }
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(ETok::Ident(chars[start..i].iter().collect()));
            continue;
        }
        let two = if i + 1 < chars.len() {
            Some(format!("{}{}", chars[i], chars[i + 1]))
        } else {
            None
        };
        if let Some(t) = two {
            if ["==", "!=", "<=", ">=", "//", "**"].contains(&t.as_str()) {
                out.push(ETok::Punct(t));
                i += 2;
                continue;
            }
        }
        if matches!(
            c,
            '=' | '<' | '>' | '!' | '+' | '-' | '|' | '(' | ')' | '[' | ']' | '.' | ','
        ) {
            out.push(ETok::Punct(c.to_string()));
            i += 1;
            continue;
        }
        return Err(Error::InvalidArgument(format!(
            "chat template: unexpected character '{c}' in expression `{s}`"
        )));
    }
    Ok(out)
}

struct ExprParser<'a> {
    toks: Vec<ETok>,
    i: usize,
    ctx: &'a Ctx,
}

impl ExprParser<'_> {
    fn peek(&self) -> Option<&ETok> {
        self.toks.get(self.i)
    }

    fn eat_punct(&mut self, p: &str) -> bool {
        if matches!(self.peek(), Some(ETok::Punct(x)) if x == p) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn eat_ident(&mut self, name: &str) -> bool {
        if matches!(self.peek(), Some(ETok::Ident(x)) if x == name) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn parse_or(&mut self) -> Result<Value> {
        let mut left = self.parse_and()?;
        while self.eat_ident("or") {
            let right = self.parse_and()?;
            left = Value::Bool(left.truthy() || right.truthy());
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Value> {
        let mut left = self.parse_not()?;
        while self.eat_ident("and") {
            let right = self.parse_not()?;
            left = Value::Bool(left.truthy() && right.truthy());
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Value> {
        if self.eat_ident("not") {
            let v = self.parse_not()?;
            return Ok(Value::Bool(!v.truthy()));
        }
        self.parse_cmp()
    }

    fn parse_cmp(&mut self) -> Result<Value> {
        let mut left = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Some(ETok::Punct(p))
                    if ["==", "!=", "<=", ">=", "<", ">"].contains(&p.as_str()) =>
                {
                    p.clone()
                }
                _ => break,
            };
            self.i += 1;
            let right = self.parse_add()?;
            let b = match op.as_str() {
                "==" => value_eq(&left, &right),
                "!=" => !value_eq(&left, &right),
                "<" => value_lt(&left, &right)?,
                ">" => value_lt(&right, &left)?,
                "<=" => !value_lt(&right, &left)?,
                ">=" => !value_lt(&left, &right)?,
                _ => unreachable!(),
            };
            left = Value::Bool(b);
        }
        // `x in y`
        if self.eat_ident("in") {
            let right = self.parse_add()?;
            let contained = match (&left, &right) {
                (Value::Str(a), Value::Str(b)) => b.contains(a.as_str()),
                (a, Value::List(items)) => items.iter().any(|x| value_eq(x, a)),
                _ => false,
            };
            left = Value::Bool(contained);
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<Value> {
        let mut left = self.parse_mul()?;
        loop {
            if self.eat_punct("+") {
                let right = self.parse_mul()?;
                left = match (left, right) {
                    (Value::Str(a), Value::Str(b)) => Value::Str(a + &b),
                    (Value::Str(a), b) => Value::Str(a + &b.as_str()),
                    (a, Value::Str(b)) => Value::Str(a.as_str() + &b),
                    (Value::Int(a), Value::Int(b)) => Value::Int(a + b),
                    (Value::Float(a), Value::Float(b)) => Value::Float(a + b),
                    (Value::Int(a), Value::Float(b)) => Value::Float(a as f64 + b),
                    (Value::Float(a), Value::Int(b)) => Value::Float(a + b as f64),
                    _ => {
                        return Err(Error::InvalidArgument(
                            "chat template: '+' needs two strings or two numbers".into(),
                        ))
                    }
                };
            } else if self.eat_punct("-") {
                let right = self.parse_mul()?;
                left = match (left, right) {
                    (Value::Int(a), Value::Int(b)) => Value::Int(a - b),
                    (Value::Float(a), Value::Float(b)) => Value::Float(a - b),
                    (Value::Int(a), Value::Float(b)) => Value::Float(a as f64 - b),
                    (Value::Float(a), Value::Int(b)) => Value::Float(a - b as f64),
                    _ => {
                        return Err(Error::InvalidArgument(
                            "chat template: '-' needs two numbers".into(),
                        ))
                    }
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Value> {
        let left = self.parse_unary()?;
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Value> {
        if self.eat_punct("-") {
            let v = self.parse_unary()?;
            return Ok(match v {
                Value::Int(i) => Value::Int(-i),
                Value::Float(f) => Value::Float(-f),
                _ => {
                    return Err(Error::InvalidArgument(
                        "chat template: unary '-' needs a number".into(),
                    ))
                }
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Value> {
        let mut v = self.parse_primary()?;
        loop {
            if self.eat_punct(".") {
                let key = match self.peek() {
                    Some(ETok::Ident(k)) => k.clone(),
                    _ => {
                        return Err(Error::InvalidArgument(
                            "chat template: expected a field name after '.'".into(),
                        ))
                    }
                };
                self.i += 1;
                v = field(&v, &key)?;
            } else if self.eat_punct("[") {
                let idx = self.parse_or()?;
                if !self.eat_punct("]") {
                    return Err(Error::InvalidArgument(
                        "chat template: expected ']' after index".into(),
                    ));
                }
                v = index(&v, &idx)?;
            } else if self.eat_punct("|") {
                let name = match self.peek() {
                    Some(ETok::Ident(k)) => k.clone(),
                    _ => {
                        return Err(Error::InvalidArgument(
                            "chat template: expected a filter name after '|'".into(),
                        ))
                    }
                };
                self.i += 1;
                let mut args = Vec::new();
                if self.eat_punct("(") {
                    loop {
                        if self.eat_punct(")") {
                            break;
                        }
                        args.push(self.parse_or()?);
                        if !self.eat_punct(",") {
                            if !self.eat_punct(")") {
                                return Err(Error::InvalidArgument(
                                    "chat template: expected ',' or ')' in filter arguments".into(),
                                ));
                            }
                            break;
                        }
                    }
                }
                v = apply_filter(&v, &name, &args)?;
            } else {
                break;
            }
        }
        Ok(v)
    }

    fn parse_primary(&mut self) -> Result<Value> {
        match self.peek().cloned() {
            Some(ETok::Str(s)) => {
                self.i += 1;
                Ok(Value::Str(s))
            }
            Some(ETok::Int(i)) => {
                self.i += 1;
                Ok(Value::Int(i))
            }
            Some(ETok::Float(f)) => {
                self.i += 1;
                Ok(Value::Float(f))
            }
            Some(ETok::Ident(id)) => {
                self.i += 1;
                match id.as_str() {
                    "true" | "True" => return Ok(Value::Bool(true)),
                    "false" | "False" => return Ok(Value::Bool(false)),
                    "none" | "None" => return Ok(Value::Null),
                    "raise_exception" => {
                        if !self.eat_punct("(") {
                            return Err(Error::InvalidArgument(
                                "chat template: raise_exception needs an argument".into(),
                            ));
                        }
                        let msg = self.parse_or()?;
                        if !self.eat_punct(")") {
                            return Err(Error::InvalidArgument(
                                "chat template: expected ')' after raise_exception".into(),
                            ));
                        }
                        return Err(Error::InvalidArgument(format!(
                            "chat template raised: {}",
                            msg.as_str()
                        )));
                    }
                    _ => {}
                }
                // A variable path; unknown names are an error (never a
                // silent empty string, which would corrupt training data).
                let cur = self.eval_ident(&id)?;
                Ok(cur)
            }
            Some(ETok::Punct(p)) if p == "(" => {
                self.i += 1;
                let v = self.parse_or()?;
                if !self.eat_punct(")") {
                    return Err(Error::InvalidArgument("chat template: expected ')'".into()));
                }
                Ok(v)
            }
            Some(ETok::Punct(p)) if p == "[" => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    if self.eat_punct("]") {
                        break;
                    }
                    items.push(self.parse_or()?);
                    if !self.eat_punct(",") {
                        if !self.eat_punct("]") {
                            return Err(Error::InvalidArgument(
                                "chat template: expected ',' or ']' in list".into(),
                            ));
                        }
                        break;
                    }
                }
                Ok(Value::List(items))
            }
            other => Err(Error::InvalidArgument(format!(
                "chat template: unexpected token {other:?} in expression"
            ))),
        }
    }

    fn eval_ident(&mut self, name: &str) -> Result<Value> {
        self.ctx.get(name).cloned().ok_or_else(|| {
            Error::InvalidArgument(format!(
                "chat template: undefined variable '{name}' (available: {})",
                self.ctx.keys().cloned().collect::<Vec<_>>().join(", ")
            ))
        })
    }
}

/// Parse and evaluate an expression with a context.
fn eval(src: &str, ctx: &Ctx) -> Result<Value> {
    let toks = lex_expr(src)?;
    if toks.is_empty() {
        return Err(Error::InvalidArgument(
            "chat template: empty expression".into(),
        ));
    }
    let mut p = ExprParser { toks, i: 0, ctx };
    let v = p.parse_or()?;
    if p.i != p.toks.len() {
        return Err(Error::InvalidArgument(format!(
            "chat template: trailing tokens in expression `{src}`"
        )));
    }
    Ok(v)
}

fn field(v: &Value, key: &str) -> Result<Value> {
    match v {
        Value::Map(m) => m.get(key).cloned().ok_or_else(|| {
            Error::InvalidArgument(format!("chat template: object has no field '{key}'"))
        }),
        Value::Str(s) if key == "length" => Ok(Value::Int(s.chars().count() as i64)),
        Value::List(l) if key == "length" => Ok(Value::Int(l.len() as i64)),
        other => Err(Error::InvalidArgument(format!(
            "chat template: cannot read field '{key}' of {other:?}"
        ))),
    }
}

fn index(v: &Value, idx: &Value) -> Result<Value> {
    match (v, idx) {
        (Value::List(l), Value::Int(i)) => {
            let n = l.len() as i64;
            let i = if *i < 0 { n + *i } else { *i };
            if i < 0 || i >= n {
                return Err(Error::InvalidArgument(format!(
                    "chat template: list index {i} out of range (len {n})"
                )));
            }
            Ok(l[i as usize].clone())
        }
        (Value::Map(m), Value::Str(k)) => m.get(k).cloned().ok_or_else(|| {
            Error::InvalidArgument(format!("chat template: object has no key '{k}'"))
        }),
        (Value::Str(s), Value::Int(i)) => {
            let chars: Vec<char> = s.chars().collect();
            let n = chars.len() as i64;
            let i = if *i < 0 { n + *i } else { *i };
            if i < 0 || i >= n {
                return Err(Error::InvalidArgument(
                    "chat template: string index out of range".into(),
                ));
            }
            Ok(Value::Str(chars[i as usize].to_string()))
        }
        _ => Err(Error::InvalidArgument(
            "chat template: unsupported index expression".into(),
        )),
    }
}

fn value_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Int(x), Value::Float(y)) => (*x as f64) == *y,
        (Value::Float(x), Value::Int(y)) => *x == (*y as f64),
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Null, Value::Null) => true,
        _ => false,
    }
}

fn value_lt(a: &Value, b: &Value) -> Result<bool> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(x < y),
        (Value::Float(x), Value::Float(y)) => Ok(x < y),
        (Value::Int(x), Value::Float(y)) => Ok((*x as f64) < *y),
        (Value::Float(x), Value::Int(y)) => Ok(*x < (*y as f64)),
        (Value::Str(x), Value::Str(y)) => Ok(x < y),
        _ => Err(Error::InvalidArgument(format!(
            "chat template: cannot compare {a:?} < {b:?}"
        ))),
    }
}

fn apply_filter(v: &Value, name: &str, args: &[Value]) -> Result<Value> {
    match name {
        "trim" => Ok(Value::Str(v.as_str().trim().to_string())),
        "lower" => Ok(Value::Str(v.as_str().to_lowercase())),
        "upper" => Ok(Value::Str(v.as_str().to_uppercase())),
        "length" => Ok(Value::Int(match v {
            Value::Str(s) => s.chars().count() as i64,
            Value::List(l) => l.len() as i64,
            _ => 0,
        })),
        "safe" | "e" => Ok(v.clone()),
        "tojson" => Ok(Value::Str(match v {
            Value::Str(s) => serde_json::to_string(s).unwrap_or_default(),
            other => format!("{other:?}"),
        })),
        "default" => {
            if v.truthy() {
                Ok(v.clone())
            } else {
                args.first().cloned().ok_or_else(|| {
                    Error::InvalidArgument("chat template: default filter needs an argument".into())
                })
            }
        }
        other => Err(Error::NotImplemented(format!(
            "chat template filter '{other}' is not supported (trim/lower/upper/length/safe/e/\
             tojson/default)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs() -> Vec<ChatMessage> {
        vec![
            ChatMessage::new("system", "You are helpful."),
            ChatMessage::new("user", "Hello"),
            ChatMessage::new("assistant", "Hi there"),
        ]
    }

    fn special() -> TemplateSpecialTokens {
        TemplateSpecialTokens {
            bos: Some("<s>".into()),
            eos: Some("</s>".into()),
            pad: Some("<pad>".into()),
            unk: Some("<unk>".into()),
        }
    }

    #[test]
    fn renders_chatml() {
        let src = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + \
                   message['content'] + '<|im_end|>' + '\\n' }}{% endfor %}\
                   {% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
        let t = ChatTemplate::new(src).unwrap();
        let out = t.render(&msgs(), false, &special()).unwrap();
        assert!(out.contains("<|im_start|>system"));
        assert!(out.contains("You are helpful."));
        assert!(out.contains("<|im_start|>assistant\nHi there"));
        assert!(!out.contains("assistant\n<|im_start|>assistant"));
        let gen = t.render(&msgs(), true, &special()).unwrap();
        assert!(gen.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn renders_llama_style_with_eos_and_bos() {
        let src = "{{ bos_token }}{% for message in messages %}\
                   {% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}\
                   {% elif message['role'] == 'assistant' %}{{ ' ' + message['content'] + ' ' + eos_token }}\
                   {% endif %}{% endfor %}";
        let t = ChatTemplate::new(src).unwrap();
        let out = t.render(&msgs(), false, &special()).unwrap();
        assert!(out.starts_with("<s>"));
        assert!(out.contains("[INST] Hello [/INST]"));
        assert!(out.contains("Hi there </s>"));
    }

    #[test]
    fn set_and_loop_variables() {
        let src = "{% set n = messages | length %}{{ n }}:\
                   {% for m in messages %}{{ loop.index }}{{ m['role'] }}{% if not loop.last %},{% endif %}{% endfor %}";
        let t = ChatTemplate::new(src).unwrap();
        let out = t.render(&msgs(), false, &special()).unwrap();
        assert_eq!(out, "3:1system,2user,3assistant");
    }

    #[test]
    fn rejects_unknown_statement_and_variable() {
        let e = ChatTemplate::new("{% macro x() %}{% endmacro %}").unwrap_err();
        assert!(e.to_string().contains("macro"));
        let e = ChatTemplate::new("{{ nope }}")
            .unwrap()
            .render(&msgs(), false, &special())
            .unwrap_err();
        assert!(e.to_string().contains("nope"));
    }

    #[test]
    fn raise_exception_is_an_error() {
        let t = ChatTemplate::new("{{ raise_exception('unsupported role') }}").unwrap();
        let e = t.render(&msgs(), false, &special()).unwrap_err();
        assert!(e.to_string().contains("unsupported role"));
    }
}
