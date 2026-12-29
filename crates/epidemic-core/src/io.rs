//! Zero-dependency CSV parsing/writing, deterministic JSON serialization, and empirical data loaders.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::compartmental::POLYMOD_AGE_LABELS_16;
use crate::error::{EpidemicError, Result};
use crate::linalg::{Matrix, WelfordStats};

/// Parsed tabular CSV document preserving header names and row strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names from line 1.
    pub headers: Vec<String>,
    /// Data rows (each row has length equal to `headers.len()`).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Returns the column index for `name`, if present.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Number of data rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` if there are no data rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Extracts a named column as finite `f64` values with 1-indexed line error reporting.
    pub fn column_f64(&self, name: &str) -> Result<Vec<f64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: format!("missing column `{name}`"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            out.push(parse_f64_cell(&row[col], idx + 2, name)?);
        }
        Ok(out)
    }

    /// Extracts a named column as `i64` integers with 1-indexed line error reporting.
    pub fn column_i64(&self, name: &str) -> Result<Vec<i64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: format!("missing column `{name}`"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let line = idx + 2;
            let raw = row[col].trim();
            let val = raw.parse::<i64>().map_err(|e| EpidemicError::ParseError {
                line,
                message: format!("invalid i64 in column `{name}` (`{raw}`): {e}"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts a named column as trimmed `String` values.
    pub fn column_strings(&self, name: &str) -> Result<Vec<String>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: format!("missing column `{name}`"),
            })?;
        Ok(self
            .rows
            .iter()
            .map(|r| r[col].trim().to_string())
            .collect())
    }
}

/// Reads a single RFC 4180 CSV record from `reader` (supporting multi-line quoted fields),
/// returning `Ok(None)` at EOF.
fn read_next_csv_record<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_num: &mut usize,
    strip_bom: bool,
) -> Result<Option<(usize, Vec<String>)>> {
    loop {
        line_buf.clear();
        let bytes = reader.read_line(line_buf)?;
        if bytes == 0 {
            return Ok(None);
        }
        let start_line = *line_num;
        *line_num += 1;

        let initial_slice = if strip_bom {
            line_buf
                .strip_prefix('\u{FEFF}')
                .unwrap_or(line_buf.as_str())
        } else {
            line_buf.as_str()
        };
        if initial_slice.trim_matches(['\r', '\n']).is_empty() {
            continue;
        }

        let mut row: Vec<String> = Vec::new();
        let mut field = String::new();
        let mut in_quotes = false;
        let mut at_field_start = true;
        let mut segment = initial_slice.to_string();

        loop {
            let mut chars = segment.chars().peekable();
            while let Some(ch) = chars.next() {
                if in_quotes {
                    if ch == '"' {
                        if chars.peek() == Some(&'"') {
                            let _ = chars.next();
                            field.push('"');
                        } else {
                            in_quotes = false;
                        }
                    } else {
                        field.push(ch);
                    }
                } else {
                    match ch {
                        '"' if at_field_start => {
                            in_quotes = true;
                            at_field_start = false;
                        }
                        ',' => {
                            row.push(std::mem::take(&mut field));
                            at_field_start = true;
                        }
                        '\r' | '\n' => {}
                        other => {
                            field.push(other);
                            at_field_start = false;
                        }
                    }
                }
            }

            if !in_quotes {
                row.push(field);
                return Ok(Some((start_line, row)));
            }

            // Multi-line quoted field continues onto next physical line.
            line_buf.clear();
            let more = reader.read_line(line_buf)?;
            if more == 0 {
                return Err(EpidemicError::ParseError {
                    line: start_line,
                    message: "unterminated quoted CSV field at EOF".to_string(),
                });
            }
            *line_num += 1;
            segment.clear();
            segment.push_str(line_buf);
        }
    }
}

/// Fast $O(1)$-row-memory streaming RFC 4180 CSV reader over any [`BufRead`] source.
pub struct StreamingCsvReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    line_buf: String,
    line_num: usize,
}

impl StreamingCsvReader<BufReader<File>> {
    /// Opens a CSV file for streaming record-by-record iteration, parsing line 1 as headers.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Self::new(BufReader::with_capacity(64 * 1024, file))
    }
}

impl<R: BufRead> StreamingCsvReader<R> {
    /// Initializes a streaming CSV reader from `reader`, consuming the header record.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut line_buf = String::with_capacity(512);
        let mut line_num = 1_usize;
        let Some((_, headers)) =
            read_next_csv_record(&mut reader, &mut line_buf, &mut line_num, true)?
        else {
            return Err(EpidemicError::ParseError {
                line: 1,
                message: "empty CSV stream (missing header row)".to_string(),
            });
        };
        Ok(Self {
            reader,
            headers,
            line_buf,
            line_num,
        })
    }

    /// Column header names parsed from the first record.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Finds the 0-based column index matching `name`.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }
}

impl<R: BufRead> Iterator for StreamingCsvReader<R> {
    type Item = Result<Vec<String>>;

    fn next(&mut self) -> Option<Self::Item> {
        match read_next_csv_record(
            &mut self.reader,
            &mut self.line_buf,
            &mut self.line_num,
            false,
        ) {
            Err(e) => Some(Err(e)),
            Ok(None) => None,
            Ok(Some((rec_line, row))) => {
                if row.len() != self.headers.len() {
                    Some(Err(EpidemicError::ParseError {
                        line: rec_line,
                        message: format!(
                            "expected {} columns matching header, found {}",
                            self.headers.len(),
                            row.len()
                        ),
                    }))
                } else {
                    Some(Ok(row))
                }
            }
        }
    }
}

/// Parses an RFC 4180 CSV string with a header row.
pub fn parse_csv_str(input: &str) -> Result<CsvTable> {
    let trimmed_bom = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    if trimmed_bom.trim().is_empty() {
        return Err(EpidemicError::ParseError {
            line: 1,
            message: "empty CSV input".to_string(),
        });
    }

    let mut records: Vec<(usize, Vec<String>)> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut at_field_start = true;
    let mut line_num = 1_usize;
    let mut row_start_line = 1_usize;

    let mut chars = trimmed_bom.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                if ch == '\n' {
                    line_num += 1;
                }
                field.push(ch);
            }
        } else {
            match ch {
                '"' if at_field_start => {
                    in_quotes = true;
                    at_field_start = false;
                }
                ',' => {
                    row.push(std::mem::take(&mut field));
                    at_field_start = true;
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                    }
                    row.push(std::mem::take(&mut field));
                    if !(row.len() == 1 && row[0].is_empty()) {
                        records.push((row_start_line, std::mem::take(&mut row)));
                    } else {
                        row.clear();
                    }
                    line_num += 1;
                    row_start_line = line_num;
                    at_field_start = true;
                }
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    if !(row.len() == 1 && row[0].is_empty()) {
                        records.push((row_start_line, std::mem::take(&mut row)));
                    } else {
                        row.clear();
                    }
                    line_num += 1;
                    row_start_line = line_num;
                    at_field_start = true;
                }
                other => {
                    field.push(other);
                    at_field_start = false;
                }
            }
        }
    }

    if in_quotes {
        return Err(EpidemicError::ParseError {
            line: row_start_line,
            message: "unterminated quoted CSV field".to_string(),
        });
    }

    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if !(row.len() == 1 && row[0].is_empty()) {
            records.push((row_start_line, row));
        }
    }

    let mut iter = records.into_iter();
    let (_, headers) = match iter.next() {
        Some(h) => h,
        None => {
            return Err(EpidemicError::ParseError {
                line: 1,
                message: "CSV input contained no header row".to_string(),
            });
        }
    };
    let n_cols = headers.len();
    let mut rows = Vec::new();
    for (rec_line, rec) in iter {
        if rec.len() != n_cols {
            return Err(EpidemicError::ParseError {
                line: rec_line,
                message: format!(
                    "expected {n_cols} columns matching header, found {}",
                    rec.len()
                ),
            });
        }
        rows.push(rec);
    }

    Ok(CsvTable { headers, rows })
}

/// Reads and parses a CSV file from disk.
pub fn read_csv_file(path: &Path) -> Result<CsvTable> {
    let contents = std::fs::read_to_string(path)?;
    parse_csv_str(&contents)
}

/// Formats a single CSV field according to RFC 4180 escaping rules.
fn push_csv_field(out: &mut String, field: &str) {
    let needs_quote = field.contains([',', '"', '\n', '\r']);
    if !needs_quote {
        out.push_str(field);
        return;
    }
    out.push('"');
    for ch in field.chars() {
        if ch == '"' {
            out.push_str("\"\"");
        } else {
            out.push(ch);
        }
    }
    out.push('"');
}

/// Writes a [`CsvTable`] to an RFC 4180 formatted string.
pub fn write_csv_string(table: &CsvTable) -> Result<String> {
    let n_cols = table.headers.len();
    if n_cols == 0 {
        return Err(EpidemicError::InvalidParameter {
            name: "headers",
            value: 0.0,
            reason: "CSV table must have at least one header column",
        });
    }
    let mut out = String::new();
    for (idx, h) in table.headers.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_csv_field(&mut out, h);
    }
    out.push('\n');

    for (r_idx, row) in table.rows.iter().enumerate() {
        if row.len() != n_cols {
            return Err(EpidemicError::DimensionMismatch {
                expected: format!("row {} len == {n_cols}", r_idx + 1),
                actual: format!("len == {}", row.len()),
            });
        }
        for (c_idx, cell) in row.iter().enumerate() {
            if c_idx > 0 {
                out.push(',');
            }
            push_csv_field(&mut out, cell);
        }
        out.push('\n');
    }
    Ok(out)
}

/// Minimal zero-dependency JSON value tree for deterministic CLI and benchmark outputs.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Finite IEEE-754 number.
    Number(f64),
    /// UTF-8 string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Ordered key-value JSON object (preserves insertion order for deterministic diffs).
    Object(Vec<(String, JsonValue)>),
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_recursive(
    val: &JsonValue,
    pretty: bool,
    indent: usize,
    out: &mut String,
) -> Result<()> {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(x) => {
            if !x.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "io::JsonValue::to_json_string",
                });
            }
            let norm = if *x == 0.0 { 0.0 } else { *x };
            let _ = write!(out, "{norm}");
        }
        JsonValue::String(s) => push_json_escaped(out, s),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if pretty {
                    out.push('\n');
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                }
                write_json_recursive(item, pretty, indent + 2, out)?;
            }
            if pretty {
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if pretty {
                    out.push('\n');
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                }
                push_json_escaped(out, k);
                out.push(':');
                if pretty {
                    out.push(' ');
                }
                write_json_recursive(v, pretty, indent + 2, out)?;
            }
            if pretty {
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

impl JsonValue {
    /// Serializes the JSON value into a deterministic string (`pretty = true` indents with 2 spaces).
    pub fn to_json_string(&self, pretty: bool) -> Result<String> {
        let mut out = String::new();
        write_json_recursive(self, pretty, 0, &mut out)?;
        Ok(out)
    }

    /// Parses an RFC 8259 JSON string into a [`JsonValue`] tree with zero external dependencies.
    pub fn parse_str(input: &str) -> Result<Self> {
        let bytes = input.as_bytes();
        let mut pos = 0_usize;
        let val = parse_json_value(input, bytes, &mut pos)?;
        skip_json_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err(EpidemicError::ParseError {
                line: 1,
                message: format!("unexpected trailing characters at byte {pos}"),
            });
        }
        Ok(val)
    }
}

fn skip_json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_json_string(input: &str, bytes: &[u8], pos: &mut usize) -> Result<String> {
    if *pos >= bytes.len() || bytes[*pos] != b'"' {
        return Err(EpidemicError::ParseError {
            line: 1,
            message: format!("expected '\"' at byte {}", *pos),
        });
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *pos += 1;
            if *pos >= bytes.len() {
                return Err(EpidemicError::ParseError {
                    line: 1,
                    message: "unterminated JSON escape".to_string(),
                });
            }
            match bytes[*pos] {
                b'"' => {
                    out.push('"');
                    *pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    *pos += 1;
                }
                b'/' => {
                    out.push('/');
                    *pos += 1;
                }
                b'b' => {
                    out.push('\u{08}');
                    *pos += 1;
                }
                b'f' => {
                    out.push('\u{0C}');
                    *pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    *pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    *pos += 1;
                }
                b't' => {
                    out.push('\t');
                    *pos += 1;
                }
                b'u' => {
                    *pos += 1;
                    if *pos + 4 > bytes.len() {
                        return Err(EpidemicError::ParseError {
                            line: 1,
                            message: "incomplete \\uXXXX JSON escape".to_string(),
                        });
                    }
                    let hex = &input[*pos..*pos + 4];
                    let code =
                        u32::from_str_radix(hex, 16).map_err(|_| EpidemicError::ParseError {
                            line: 1,
                            message: format!("invalid \\u{hex} escape"),
                        })?;
                    let ch = char::from_u32(code).ok_or_else(|| EpidemicError::ParseError {
                        line: 1,
                        message: format!("invalid Unicode scalar \\u{hex}"),
                    })?;
                    out.push(ch);
                    *pos += 4;
                }
                other => {
                    return Err(EpidemicError::ParseError {
                        line: 1,
                        message: format!("invalid JSON escape \\{}", other as char),
                    });
                }
            }
        } else {
            let tail = &input[*pos..];
            let Some(ch) = tail.chars().next() else {
                break;
            };
            out.push(ch);
            *pos += ch.len_utf8();
        }
    }
    Err(EpidemicError::ParseError {
        line: 1,
        message: "unterminated JSON string".to_string(),
    })
}

fn parse_json_value(input: &str, bytes: &[u8], pos: &mut usize) -> Result<JsonValue> {
    skip_json_ws(bytes, pos);
    if *pos >= bytes.len() {
        return Err(EpidemicError::ParseError {
            line: 1,
            message: "unexpected EOF while parsing JSON".to_string(),
        });
    }
    match bytes[*pos] {
        b'n' => {
            if bytes[*pos..].starts_with(b"null") {
                *pos += 4;
                Ok(JsonValue::Null)
            } else {
                Err(EpidemicError::ParseError {
                    line: 1,
                    message: format!("invalid token at byte {}", *pos),
                })
            }
        }
        b't' => {
            if bytes[*pos..].starts_with(b"true") {
                *pos += 4;
                Ok(JsonValue::Bool(true))
            } else {
                Err(EpidemicError::ParseError {
                    line: 1,
                    message: format!("invalid token at byte {}", *pos),
                })
            }
        }
        b'f' => {
            if bytes[*pos..].starts_with(b"false") {
                *pos += 5;
                Ok(JsonValue::Bool(false))
            } else {
                Err(EpidemicError::ParseError {
                    line: 1,
                    message: format!("invalid token at byte {}", *pos),
                })
            }
        }
        b'"' => Ok(JsonValue::String(parse_json_string(input, bytes, pos)?)),
        b'[' => {
            *pos += 1;
            skip_json_ws(bytes, pos);
            let mut items = Vec::new();
            if *pos < bytes.len() && bytes[*pos] == b']' {
                *pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                items.push(parse_json_value(input, bytes, pos)?);
                skip_json_ws(bytes, pos);
                if *pos >= bytes.len() {
                    return Err(EpidemicError::ParseError {
                        line: 1,
                        message: "unterminated JSON array".to_string(),
                    });
                }
                if bytes[*pos] == b']' {
                    *pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                if bytes[*pos] != b',' {
                    return Err(EpidemicError::ParseError {
                        line: 1,
                        message: format!("expected ',' or ']' at byte {}", *pos),
                    });
                }
                *pos += 1;
            }
        }
        b'{' => {
            *pos += 1;
            skip_json_ws(bytes, pos);
            let mut entries = Vec::new();
            if *pos < bytes.len() && bytes[*pos] == b'}' {
                *pos += 1;
                return Ok(JsonValue::Object(entries));
            }
            loop {
                skip_json_ws(bytes, pos);
                let key = parse_json_string(input, bytes, pos)?;
                skip_json_ws(bytes, pos);
                if *pos >= bytes.len() || bytes[*pos] != b':' {
                    return Err(EpidemicError::ParseError {
                        line: 1,
                        message: format!("expected ':' after object key `{key}`"),
                    });
                }
                *pos += 1;
                let val = parse_json_value(input, bytes, pos)?;
                entries.push((key, val));
                skip_json_ws(bytes, pos);
                if *pos >= bytes.len() {
                    return Err(EpidemicError::ParseError {
                        line: 1,
                        message: "unterminated JSON object".to_string(),
                    });
                }
                if bytes[*pos] == b'}' {
                    *pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                if bytes[*pos] != b',' {
                    return Err(EpidemicError::ParseError {
                        line: 1,
                        message: format!("expected ',' or '}}' at byte {}", *pos),
                    });
                }
                *pos += 1;
            }
        }
        b'-' | b'0'..=b'9' => {
            let start = *pos;
            while *pos < bytes.len()
                && matches!(bytes[*pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
            {
                *pos += 1;
            }
            let raw = &input[start..*pos];
            let num = raw.parse::<f64>().map_err(|e| EpidemicError::ParseError {
                line: 1,
                message: format!("invalid JSON number `{raw}`: {e}"),
            })?;
            if !num.is_finite() {
                return Err(EpidemicError::NonFiniteValue {
                    context: "JsonValue::parse_str",
                });
            }
            Ok(JsonValue::Number(num))
        }
        _ => Err(EpidemicError::ParseError {
            line: 1,
            message: format!("unexpected byte '{}' at {pos}", bytes[*pos] as char),
        }),
    }
}

/// Parses a single finite `f64` cell with contextual line number.
fn parse_f64_cell(raw: &str, line: usize, col_name: &str) -> Result<f64> {
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|e| EpidemicError::ParseError {
            line,
            message: format!("invalid float in column `{col_name}` (`{raw}`): {e}"),
        })?;
    if !val.is_finite() {
        return Err(EpidemicError::NonFiniteValue {
            context: "io::parse_f64_cell",
        });
    }
    Ok(val)
}

/// Single age-group demographic and epidemiological profile record (e.g., 16-bracket US Census + CDC/VAERS).
#[derive(Debug, Clone, PartialEq)]
pub struct AgeDemographicsRow {
    /// Age stratum label (e.g., `"0-4"`, `"65-69"`, `"75+"`).
    pub age_group: String,
    /// Stratum population count $N_a > 0$.
    pub population: f64,
    /// Relative susceptibility $u_a > 0$.
    pub susceptibility: f64,
    /// Unvaccinated infection fatality ratio $\mathrm{ifr}_a \in [0, 1]$.
    pub ifr: f64,
    /// Remaining life expectancy in years $e_a > 0$ (for YLL optimization).
    pub remaining_life_expectancy: f64,
}

/// Age-stratified demographic table loaded from CSV.
#[derive(Debug, Clone, PartialEq)]
pub struct AgeDemographics {
    /// Ordered age-stratum rows.
    pub rows: Vec<AgeDemographicsRow>,
}

impl AgeDemographics {
    /// Parses age-group demographics from an already-loaded [`CsvTable`].
    pub fn from_csv_table(table: &CsvTable) -> Result<Self> {
        let req = |name: &str| -> Result<usize> {
            table
                .column_index(name)
                .ok_or_else(|| EpidemicError::ParseError {
                    line: 1,
                    message: format!("missing required column `{name}`"),
                })
        };
        let i_age = req("age_group")?;
        let i_pop = req("population")?;
        let i_susc = req("susceptibility")?;
        let i_ifr = req("ifr")?;
        let i_le = req("remaining_life_expectancy")?;

        if table.rows.is_empty() {
            return Err(EpidemicError::ParseError {
                line: 2,
                message: "demographics table contains no data rows".to_string(),
            });
        }

        let mut rows = Vec::with_capacity(table.rows.len());
        for (idx, rec) in table.rows.iter().enumerate() {
            let line = idx + 2;
            let age_group = rec[i_age].trim().to_string();
            let population = parse_f64_cell(&rec[i_pop], line, "population")?;
            let susceptibility = parse_f64_cell(&rec[i_susc], line, "susceptibility")?;
            let ifr = parse_f64_cell(&rec[i_ifr], line, "ifr")?;
            let remaining_life_expectancy =
                parse_f64_cell(&rec[i_le], line, "remaining_life_expectancy")?;

            if population <= 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "population",
                    value: population,
                    reason: "population must be > 0",
                });
            }
            if susceptibility < 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "susceptibility",
                    value: susceptibility,
                    reason: "susceptibility must be >= 0",
                });
            }
            if !(0.0..=1.0).contains(&ifr) {
                return Err(EpidemicError::InvalidParameter {
                    name: "ifr",
                    value: ifr,
                    reason: "ifr must lie in [0, 1]",
                });
            }
            if remaining_life_expectancy < 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "remaining_life_expectancy",
                    value: remaining_life_expectancy,
                    reason: "remaining_life_expectancy must be >= 0",
                });
            }

            rows.push(AgeDemographicsRow {
                age_group,
                population,
                susceptibility,
                ifr,
                remaining_life_expectancy,
            });
        }

        Ok(Self { rows })
    }

    /// Loads age-group demographics from a CSV file.
    pub fn from_csv_file(path: &Path) -> Result<Self> {
        let table = read_csv_file(path)?;
        Self::from_csv_table(&table)
    }

    /// Number of age strata.
    pub fn num_groups(&self) -> usize {
        self.rows.len()
    }
}

/// Daily incidence time series for Cori et al. (2013) $R_t$ estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct IncidenceSeries {
    /// Optional calendar date strings aligned with `cases`.
    pub dates: Vec<String>,
    /// Daily new case counts $I_t \ge 0$.
    pub cases: Vec<f64>,
}

impl IncidenceSeries {
    /// Parses a daily incidence series from a [`CsvTable`] using named `date_col` and `cases_col`.
    pub fn from_csv_table(table: &CsvTable, date_col: &str, cases_col: &str) -> Result<Self> {
        let i_date = table
            .column_index(date_col)
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: format!("missing date column `{date_col}`"),
            })?;
        let i_cases = table
            .column_index(cases_col)
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: format!("missing cases column `{cases_col}`"),
            })?;
        if table.rows.is_empty() {
            return Err(EpidemicError::ParseError {
                line: 2,
                message: "incidence table contains no data rows".to_string(),
            });
        }

        let mut dates = Vec::with_capacity(table.rows.len());
        let mut cases = Vec::with_capacity(table.rows.len());
        for (idx, rec) in table.rows.iter().enumerate() {
            let line = idx + 2;
            let count = parse_f64_cell(&rec[i_cases], line, cases_col)?;
            if count < 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "cases",
                    value: count,
                    reason: "incidence counts must be >= 0",
                });
            }
            dates.push(rec[i_date].trim().to_string());
            cases.push(count);
        }
        Ok(Self { dates, cases })
    }

    /// Loads a daily incidence series from a CSV file using named `date_col` and `cases_col`.
    pub fn from_csv_file(path: &Path, date_col: &str, cases_col: &str) -> Result<Self> {
        let table = read_csv_file(path)?;
        Self::from_csv_table(&table, date_col, cases_col)
    }
}

/// Loads a square numeric contact matrix from a CSV file (supporting both headerless/numeric
/// square CSVs and header + row-label age-bracket tables).
pub fn read_contact_matrix_csv(path: &Path) -> Result<Matrix> {
    let table = read_csv_file(path)?;
    parse_contact_matrix_table(&table)
}

/// Extracts a square non-negative contact [`Matrix`] from a parsed [`CsvTable`].
pub fn parse_contact_matrix_table(table: &CsvTable) -> Result<Matrix> {
    let n_cols = table.headers.len();
    let headers_all_numeric = table
        .headers
        .iter()
        .all(|h| h.trim().parse::<f64>().is_ok());

    let (numeric_rows, col_offset, n): (Vec<(usize, &[String])>, usize, usize) =
        if headers_all_numeric && table.rows.len() + 1 == n_cols {
            // Headerless square numeric CSV where line 1 was row 0.
            let mut all = Vec::with_capacity(n_cols);
            all.push((1_usize, table.headers.as_slice()));
            for (idx, r) in table.rows.iter().enumerate() {
                all.push((idx + 2, r.as_slice()));
            }
            (all, 0, n_cols)
        } else if table.rows.len() == n_cols {
            // Column header row + N purely numeric rows.
            let all = table
                .rows
                .iter()
                .enumerate()
                .map(|(idx, r)| (idx + 2, r.as_slice()))
                .collect();
            (all, 0, n_cols)
        } else if n_cols >= 2 && table.rows.len() == n_cols - 1 {
            // Header row + leading row-label column (column 0) + N numeric columns.
            let all = table
                .rows
                .iter()
                .enumerate()
                .map(|(idx, r)| (idx + 2, r.as_slice()))
                .collect();
            (all, 1, n_cols - 1)
        } else {
            return Err(EpidemicError::DimensionMismatch {
                expected: "square NxN numeric CSV (with optional headers/row labels)".to_string(),
                actual: format!("{} data rows x {} columns", table.rows.len(), n_cols),
            });
        };

    let mut data = Vec::with_capacity(n * n);
    for (line, row) in numeric_rows {
        for cell in &row[col_offset..col_offset + n] {
            let val = parse_f64_cell(cell, line, "contact")?;
            if val < 0.0 {
                return Err(EpidemicError::InvalidParameter {
                    name: "contact_matrix",
                    value: val,
                    reason: "contact matrix entries must be >= 0",
                });
            }
            data.push(val);
        }
    }

    Matrix::from_vec(n, n, data)
}

/// Empirical US demographic and life-expectancy calibration summary streamed from real
/// CDC NCHS USALEEP (`cdc_usaleep_real.csv`) and CDC PLACES / ACS (`cdc_places_acs_real.csv`) tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CdcEmpiricalSummary {
    /// Number of valid census-tract life-expectancy records streamed from USALEEP.
    pub usaleep_tract_count: usize,
    /// Mean census-tract life expectancy at birth (years).
    pub mean_life_expectancy_birth: f64,
    /// Unbiased sample standard deviation of tract life expectancy (years).
    pub sd_life_expectancy_birth: f64,
    /// Standard error of the mean life expectancy at birth.
    pub se_mean_life_expectancy: f64,
    /// Number of `AGE65` census-tract records streamed from CDC PLACES / ACS.
    pub places_age65_tract_count: usize,
    /// Population-weighted share of population aged 65+ in `[0, 1]`.
    pub pop_weighted_age65_share: f64,
    /// Population-weighted household crowding prevalence (%) from `CROWD` tracts.
    pub pop_weighted_crowding_pct: f64,
}

/// Streams real CDC NCHS USALEEP and CDC PLACES / ACS CSV files in $O(1)$ row memory
/// and computes population-weighted demographic and life-expectancy calibration moments.
pub fn summarize_cdc_empirical_files(
    usaleep_csv: &Path,
    places_csv: &Path,
) -> Result<CdcEmpiricalSummary> {
    let usa_stream = StreamingCsvReader::open(usaleep_csv)?;
    let i_le = usa_stream
        .column_index("le_birth_yr")
        .ok_or_else(|| EpidemicError::ParseError {
            line: 1,
            message: "USALEEP CSV missing `le_birth_yr` column".to_string(),
        })?;

    let mut le_stats = WelfordStats::new();
    for rec_res in usa_stream {
        let rec = rec_res?;
        let raw = rec[i_le].trim();
        if raw.is_empty() {
            continue;
        }
        if let Ok(val) = raw.parse::<f64>() {
            if val.is_finite() && val > 0.0 {
                le_stats.push(val)?;
            }
        }
    }
    if le_stats.count() < 2 {
        return Err(EpidemicError::ParseError {
            line: 2,
            message: "USALEEP CSV contained fewer than 2 valid `le_birth_yr` records".to_string(),
        });
    }

    let places_stream = StreamingCsvReader::open(places_csv)?;
    let i_mid =
        places_stream
            .column_index("measure_id")
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: "CDC PLACES CSV missing `measure_id` column".to_string(),
            })?;
    let i_val =
        places_stream
            .column_index("data_value")
            .ok_or_else(|| EpidemicError::ParseError {
                line: 1,
                message: "CDC PLACES CSV missing `data_value` column".to_string(),
            })?;
    let i_pop = places_stream
        .column_index("total_population")
        .ok_or_else(|| EpidemicError::ParseError {
            line: 1,
            message: "CDC PLACES CSV missing `total_population` column".to_string(),
        })?;

    let mut age65_count = 0_usize;
    let mut age65_num = 0.0_f64;
    let mut age65_den = 0.0_f64;
    let mut crowd_num = 0.0_f64;
    let mut crowd_den = 0.0_f64;

    for rec_res in places_stream {
        let rec = rec_res?;
        let mid = rec[i_mid].trim();
        if mid != "AGE65" && mid != "CROWD" {
            continue;
        }
        let (Ok(dv), Ok(pop)) = (
            rec[i_val].trim().parse::<f64>(),
            rec[i_pop].trim().parse::<f64>(),
        ) else {
            continue;
        };
        if !dv.is_finite() || !pop.is_finite() || dv < 0.0 || pop <= 0.0 {
            continue;
        }
        if mid == "AGE65" {
            age65_count += 1;
            age65_num += (dv / 100.0) * pop;
            age65_den += pop;
        } else {
            crowd_num += dv * pop;
            crowd_den += pop;
        }
    }

    if age65_count == 0 || age65_den <= 0.0 {
        return Err(EpidemicError::ParseError {
            line: 2,
            message: "CDC PLACES CSV contained no valid `AGE65` rows".to_string(),
        });
    }

    let mean_le = le_stats.mean().unwrap_or(78.5);
    let sd_le = le_stats.sample_std().unwrap_or(0.0);
    let se_le = sd_le / (le_stats.count() as f64).sqrt();

    Ok(CdcEmpiricalSummary {
        usaleep_tract_count: le_stats.count(),
        mean_life_expectancy_birth: mean_le,
        sd_life_expectancy_birth: sd_le,
        se_mean_life_expectancy: se_le,
        places_age65_tract_count: age65_count,
        pop_weighted_age65_share: (age65_num / age65_den).clamp(0.01, 0.99),
        pop_weighted_crowding_pct: if crowd_den > 0.0 {
            crowd_num / crowd_den
        } else {
            0.0
        },
    })
}

/// Anchors a 16-age-group (`0-4` through `75+`) [`AgeDemographics`] table to empirical
/// [`CdcEmpiricalSummary`] moments (matching exact population-weighted `65+` share across
/// strata `65-69`, `70-74`, `75+` and scaling remaining life expectancy to USALEEP $e_0$).
pub fn anchor_16_age_demographics(
    cdc: &CdcEmpiricalSummary,
    total_population: f64,
) -> Result<AgeDemographics> {
    if !total_population.is_finite() || total_population <= 0.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "total_population",
            value: total_population,
            reason: "total_population must be finite and > 0",
        });
    }
    if !cdc.mean_life_expectancy_birth.is_finite() || cdc.mean_life_expectancy_birth <= 10.0 {
        return Err(EpidemicError::InvalidParameter {
            name: "mean_life_expectancy_birth",
            value: cdc.mean_life_expectancy_birth,
            reason: "mean_life_expectancy_birth must be finite and > 10",
        });
    }

    // Baseline ACS 16-bracket shape (first 13 brackets < 65 sum to 0.8284; last 3 brackets 65+ sum to 0.1716).
    const BASE_SHARES: [f64; 16] = [
        0.0568, 0.0604, 0.0631, 0.0642, 0.0655, 0.0682, 0.0695, 0.0668, 0.0628, 0.0604, 0.0627,
        0.0642, 0.0638, 0.0558, 0.0462, 0.0696,
    ];
    const BASE_IFR: [f64; 16] = [
        0.00003, 0.00002, 0.00002, 0.00004, 0.00008, 0.00015, 0.00030, 0.00055, 0.0010, 0.0018,
        0.0035, 0.0065, 0.0125, 0.0240, 0.0480, 0.1150,
    ];
    const BASE_LE: [f64; 16] = [
        76.5, 71.7, 66.8, 61.9, 57.1, 52.3, 47.6, 42.9, 38.3, 33.7, 29.2, 24.9, 20.8, 16.9, 13.3,
        8.2,
    ];

    let base_under65: f64 = BASE_SHARES[..13].iter().sum();
    let base_65plus: f64 = BASE_SHARES[13..].iter().sum();
    let target_65 = cdc.pop_weighted_age65_share.clamp(0.02, 0.60);
    let target_u65 = 1.0 - target_65;
    // Scale remaining life expectancies proportionally so bracket 0-4 (midpoint age 2.5) aligns with e0 - 2.25.
    let le_scale = ((cdc.mean_life_expectancy_birth - 2.25) / BASE_LE[0]).max(0.5);

    let mut rows = Vec::with_capacity(16);
    for a in 0..16 {
        let share = if a < 13 {
            BASE_SHARES[a] * (target_u65 / base_under65)
        } else {
            BASE_SHARES[a] * (target_65 / base_65plus)
        };
        rows.push(AgeDemographicsRow {
            age_group: POLYMOD_AGE_LABELS_16[a].to_string(),
            population: share * total_population,
            susceptibility: 1.0,
            ifr: BASE_IFR[a],
            remaining_life_expectancy: BASE_LE[a] * le_scale,
        });
    }

    Ok(AgeDemographics { rows })
}
