# Rust style for ULTK

ULTK's Rust code follows **Google's Rust Style Guide**: <https://google.github.io/styleguide/rustguide.html>.  This
page condenses the rules that apply to this repository (the guide also has rules for Chromium, Android and Fuchsia
that do not), and says how we apply them.  When in doubt, the guide itself is the reference; where it is silent, follow
the [official Rust style guide](https://doc.rust-lang.org/nightly/style-guide/) and the
[Rust API Guidelines](https://rust-lang.github.io/api-guidelines/), as it does.

Before committing, run from the `rust` directory:

```bash
cargo fmt
```

```bash
cargo clippy --all-targets -- -D warnings
```

```bash
cargo test
```

## Goals

Prioritize readability and maintainability over ease of writing; stay consistent with the wider Rust ecosystem; and
only keep rules that pull their weight.

## Library and application code

API design rules are binding for library code (the crates' public APIs), and strong recommendations for application
code (e.g. the benchmark binary), which should favor simplicity and directness over generality.

## Code organization

- **Name files and leaf modules after their primary item**: `struct Bits` lives in `bits.rs`.
- **Don't implement APIs in non-leaf modules**: `lib.rs` only declares modules and re-exports (`pub use`) their public
  items, plus the crate's documentation.  (A `mod tests` inside a leaf module is fine.)
- **Crates use the conventional Cargo layout** (`src/`, `tests/`, `src/bin/`).  Prefer small crates focused on one
  abstraction; split a crate rather than nesting many directories in it.
- **No glob imports** (`use foo::*`), except `use super::*` in an inline `mod tests`, and `use SomeEnum::*` (or a few
  of its variants) inside a function that mostly deals with that enum.  Don't define preludes.
- **One module per `use` statement** (rustfmt's `imports_granularity = "Module"`, which we follow by hand since it is
  not on stable rustfmt): `use foo::bar::{Bar, Baz};` and `use foo::Foo;`, not `use foo::{Foo, bar::Bar};`.
- **Prefer locally scoped trait imports**: import a trait inside the function that uses it, unless it is used throughout
  the file.
- **Call functions from other modules qualified by their module**: `use std::mem;` then `mem::take(...)`, not
  `use std::mem::take;`.
- **Import types and traits, and use them unqualified**: `use indexmap::IndexSet;` then `IndexSet`.  Qualify only to
  disambiguate (e.g. `io::Error`), or rename (`use std::io::Error as IoError`).

## Formatting

- Format with rustfmt; `rust/rustfmt.toml` sets `max_width = 100`.  The guide also asks for
  `hex_literal_case = "Lower"` and `format_macro_matchers = true`, which are not on stable rustfmt: write hex literals
  in lowercase, and format macro matchers by hand.
- Write invisible characters in literals as escapes (e.g. `\u{200D}`).
- Only use `#[rustfmt::skip]` for deliberate manual alignment (e.g. a matrix) or generated code, never for personal
  preference.

## Ownership and borrowing

- **Avoid `Rc` and `Arc`**: prefer unique ownership and borrowing, unless the alternative is unreasonably complex.
- **Prefer borrows over deep copies**: only `.clone()` when a copy is really needed, keeping performance in mind.

## Function inputs and outputs

- **Accept the most flexible reference**: `&T` not `&Box<T>`, `&[T]` not `&Vec<T>`, `&str` not `&String`, `Option<&T>`
  not `&Option<T>`.
- **Return iterators** (`impl Iterator`) rather than `Vec` in reusable library code, unless most callers need a vector,
  the implementation naturally builds one, it will be indexed, or the function's purpose is to build a collection.
- **Accept iterators** (`impl IntoIterator`) in reusable library code that only iterates; slices are fine in application
  code.
- **`impl Into<T>` parameters** only where call-site ergonomics really matter (almost never in application code).
- **Prefer an `enum` to a `bool` parameter** when the meaning is not obvious (e.g. `ErrorHandling::Skip` rather than
  `ignore_errors: true`); otherwise comment the argument.
- **Report errors by the API contract**:
    - `Option` for simple, expected failures with an obvious cause;
    - `Result` for recoverable failures the caller needs details about;
    - `panic!` for bugs and violated preconditions (document them under `# Panics`).  Binaries for developers and tests
      may panic.

## Types

- **Use a newtype** (e.g. `struct RuleId(u32)`) rather than a type alias when the type has its own meaning or API,
  might change representation, or could be confused with another (e.g. rule and symbol identifiers).  Type aliases are
  fine for plain abbreviations (e.g. `type Cost = u64`).
- **Prefer named fields** to tuples and tuple structs with more than one field, except in very local code.

## Traits

- **Implement standard traits** instead of custom methods with the same purpose (`FromStr`, not `fn from_str`), and use
  `#[derive(...)]` whenever possible.
- **Error types** implement `Display` and `std::error::Error`, and `Copy` when possible.  Most types should implement
  `Clone` (unless they own an external resource), `Default` if they have a natural default (or a `new()` without
  arguments), and `Hash` + `Eq` if they are likely map keys.
- **Generics over `dyn Trait`** in library parameters, except where code size matters (or, as in `ClosureSemantics`,
  where values of different types must be stored together).
- **Only define a trait** for generic programming, for `impl Trait`/`dyn Trait`, or as an extension trait (named
  `...Ext`); not merely to organize code.
- **Options structs** (all public fields, a "bag of options") implement `Default`, so they can be written
  `Options { field: value, ..Options::default() }`.
- **Pair important `From` impls** with an explicit constructor (`new`, `from_foo`).

## Macros

Prefer, in order: ordinary functions, types and traits; `macro_rules!`; other code generation; procedural macros.  Use
a macro only when its benefit clearly outweighs that tools and readers understand it less well (e.g. the small
`with_slice!` in `ultk-crasp`, which dispatches over integer types).

## Naming

- Follow the standard library's naming: `as_`, `to_`, `into_` conversions with the matching `self` conventions
  (`wrong_self_convention`); `new`, `new_with_foo`, `try_new` (if it returns a `Result`) for constructors; `from_foo`
  for conversions with a `From` impl.
- **Getters and setters**: `foo()` returns `&T` (or `T` if `Copy`), `foo_mut()` returns `&mut T`, `set_foo(value)`,
  `take_foo()` (clears and returns), `replace_foo(value)` (returns the old value), `with_foo(|foo| ...)` for access
  through a closure.
- **Lifetimes** have descriptive names (`'enumerator`), except `'_`, and single letters for a simple input-output
  relationship (at most two).
- **Generic parameters** are short and suggest their main trait bound (`S: Semantics`); `T` and `U` for unconstrained
  types.
- **Avoid abbreviations** that outsiders would not know, and never abbreviate by deleting letters (`count`, not `cnt`).

## Documentation

- Document every public item (`missing_docs` is on).  Use `///` for items and `//!` at the top of a module or crate, in
  Markdown, with capitalization and punctuation.  Use `//` for implementation comments; mixing both is encouraged.
- Say something the code does not already say; don't explain the language, and omit comments that only restate a name.
  Self-explanatory enum variants need no comment.
- Always document when a function can panic (`# Panics`), and the errors it returns (`# Errors`).  Include examples
  where they help show how a crate is used (doc tests are run by `cargo test`).

## Other features

- **No `unsafe` code** (`unsafe_code` is forbidden in this workspace).  If it ever becomes necessary: isolate it in a
  safe abstraction, ideally a separate crate, with a `// SAFETY:` comment and a justification (with benchmarks, if the
  reason is performance).
- **No unstable features**: the code builds on stable Rust.
- **Implement expected API sets together**: e.g. `is_empty()` alongside `len()`.
- **Mark public enums `#[non_exhaustive]`** if variants may be added later (e.g. error enums); enums describing a fixed
  set need not be.  The same applies to public structs with public fields, unless they are options structs meant to be
  built with `..Default::default()`.
- **`#[must_use]`** on functions whose results must not be ignored (e.g. pure functions), unless their return type is
  already `#[must_use]` (like `Result`).
- **Only mark public functions `const`** if they will stay `const`.
- **Overload operators** only for their mathematical or logical meaning.
- **Don't run code before `main()`**, and don't use `panic::catch_unwind`.

## Implementation

- **Don't overuse type inference**: add types to `let` bindings where a reader could not easily infer them, especially
  for `.into()`, `.parse()`, `.collect()` and long iterator chains; prefer them to turbofishes.
- **Prefer pattern matching to check-then-unwrap**: `if let Some(value) = option`, not
  `if option.is_some() { option.unwrap() }`.
- **Prefer `expect` to `unwrap`**, with a message saying why the value must be there.
- **Give assertions context**: `assert!(x, "why this should hold, or what went wrong: {value:?}")`, rather than a
  comment or a message that repeats the condition.
- **Prefer `for` loops to long combinator chains**, and don't build a chain in the header of a `for` loop: assign it to
  a named variable first.  Avoid `Iterator::for_each`.
- **Use `format!`/`write!`** to concatenate more than two strings or to substitute into a template.

## Tests

Use the standard `#[test]` framework: unit tests in a `mod tests` at the end of a file, and integration tests in a
crate's `tests/` directory.
