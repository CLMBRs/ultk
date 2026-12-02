//! The [`rule!`](crate::rule) macro, for writing the closures of a [`ClosureSemantics`](crate::ClosureSemantics).

/// Writes a rule with its meaning, for [`ClosureGrammar`](crate::ClosureGrammar), or just the meaning of a rule, for
/// [`ClosureSemantics`](crate::ClosureSemantics).
///
/// # A rule with its meaning
///
/// `rule!(name: child symbols -> result symbol, closure)` is a [`RuleDefinition`](crate::RuleDefinition), in the
/// notation `name: argument types -> return type` used in ULTK's C-RASP example:
///
/// - `name` is a string literal, or any expression in parentheses that gives a `String` or `&str` (e.g.
///   `(format!("Q_{symbol}"))`);
/// - symbols are written as plain names (e.g. `bool`, `Counts`), and only need to be consistent between rules;
/// - for a terminal, there are no child symbols (`"true": -> bool`), and the closure takes no arguments
///   (`|| ...`);
/// - otherwise, the closure has one argument per child, as below.
///
/// # Just the meaning
///
/// `rule!(|a, b| body)` is a closure for [`ClosureSemantics::set_rule`](crate::ClosureSemantics::set_rule) (or, if
/// the body returns a `Result`, [`try_set_rule`](crate::ClosureSemantics::try_set_rule)).  `ClosureSemantics` calls
/// its closures with the meanings of all children in one slice (`&[&V]`), since rules have different numbers of
/// children; this turns a closure with one argument per child into one that takes such a slice, by matching the
/// slice against the arguments.
///
/// - **Plain arguments** (`|p, q|`) are references to the children's meanings (`&V`).
/// - **Patterns** destructure the meanings, which is convenient when `V` is an `enum` with one variant per symbol:
///   `|Value::Number(x), Value::Number(y)|` binds `x` and `y` to the contents of `Number` meanings.
///
/// Closures capture by `move`, like any closure given to `ClosureSemantics`.
///
/// # Panics
///
/// The closure of a non-terminal rule panics if it is given the wrong number of children, or children that do not
/// match its patterns.  Neither can happen if the rule's symbols match the closure, since every child of a rule has the
/// symbol in its right-hand side; so a panic means the meaning does not fit the rule.
///
/// # Examples
///
/// Rules with their meanings, where meanings are an `enum` with one variant per symbol:
///
/// ```
/// use ultk_enumeration::{ClosureGrammar, rule};
///
/// #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
/// enum Value {
///     #[default]
///     Empty,
///     Truth(bool),
///     Number(i64),
/// }
///
/// let (grammar, semantics) = ClosureGrammar::from_rules(
///     "bool",
///     [
///         rule!("and": bool, bool -> bool, |Value::Truth(p), Value::Truth(q)| Value::Truth(*p && *q)),
///         rule!("<": int, int -> bool, |Value::Number(x), Value::Number(y)| Value::Truth(x < y)),
///         rule!("1": -> int, || Value::Number(1)),
///     ],
/// )
/// .expect("distinct rule names");
/// assert_eq!(grammar.symbols(), ["bool", "int"]);
/// ```
///
/// Just the meaning, for a grammar built separately:
///
/// ```
/// use ultk_enumeration::{ClosureSemantics, Grammar, rule};
///
/// let mut grammar = Grammar::new("bool");
/// let boolean = grammar.start();
/// let and = grammar.add_rule("and", boolean, &[boolean, boolean]).expect("a new rule");
/// let not = grammar.add_rule("not", boolean, &[boolean]).expect("a new rule");
///
/// let mut semantics: ClosureSemantics<u8> = ClosureSemantics::new(&grammar);
/// semantics.set_rule(and, rule!(|p, q| p & q));
/// semantics.set_rule(not, rule!(|p| !p));
/// ```
#[macro_export]
macro_rules! rule {
    // just the meaning of a non-terminal rule
    (|$($argument:pat_param),+ $(,)?| $body:expr) => {
        move |children: &[&_]| {
            let &[$($argument),+] = children else {
                panic!(
                    "a rule with arguments `{}` was applied to children of the wrong number or symbols",
                    stringify!($($argument),+)
                );
            };
            $body
        }
    };
    // a terminal rule with its meaning
    ($name:tt : -> $lhs:ident, || $body:expr) => {{
        // a name computed by an expression is written in parentheses, which are not needed here
        #[allow(unused_parens)]
        let name = $name;
        $crate::RuleDefinition::terminal(name, stringify!($lhs), move || $body)
    }};
    // a non-terminal rule with its meaning
    ($name:tt : $($rhs:ident),+ -> $lhs:ident, |$($argument:pat_param),+ $(,)?| $body:expr) => {{
        #[allow(unused_parens)]
        let name = $name;
        $crate::RuleDefinition::non_terminal(
            name,
            stringify!($lhs),
            &[$(stringify!($rhs)),+],
            $crate::rule!(|$($argument),+| $body),
        )
    }};
}
