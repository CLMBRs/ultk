//! The [`rule!`](crate::rule) macro, for writing the closures of a [`ClosureSemantics`](crate::ClosureSemantics).

/// Writes the meaning of a non-terminal rule as a closure with one argument per child, for
/// [`ClosureSemantics::set_rule`](crate::ClosureSemantics::set_rule) (or, if the body returns a `Result`,
/// [`try_set_rule`](crate::ClosureSemantics::try_set_rule)).
///
/// `ClosureSemantics` calls its closures with the meanings of all children in one slice (`&[&V]`), since rules have
/// different numbers of children.  `rule!(|a, b| body)` turns a closure with named arguments into one that takes such
/// a slice: it matches the slice against the argument patterns, then evaluates `body`.
///
/// - **Plain arguments** (`|p, q|`) are references to the children's meanings (`&V`).
/// - **Patterns** destructure the meanings, which is convenient when `V` is an `enum` with one variant per symbol:
///   `|Value::Number(x), Value::Number(y)|` binds `x` and `y` to the contents of `Number` meanings.
///
/// The closure captures by `move`, like any closure given to `ClosureSemantics`.
///
/// # Panics
///
/// The resulting closure panics if it is given the wrong number of children, or children that do not match the
/// patterns.  Neither can happen if the rule's right-hand side (in the grammar) matches the closure, since every child
/// of a rule has the symbol in its right-hand side; so a panic means the semantics does not fit the grammar.
///
/// # Examples
///
/// ```
/// use ultk_enumeration::{ClosureSemantics, Grammar, rule};
///
/// #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
/// enum Value {
///     #[default]
///     Empty,
///     Truth(bool),
///     Number(i64),
/// }
///
/// let mut grammar = Grammar::new("bool");
/// let truth = grammar.start();
/// let number = grammar.symbol("int");
/// let and = grammar.add_rule("and", truth, &[truth, truth]).expect("a new rule");
/// let less = grammar.add_rule("<", truth, &[number, number]).expect("a new rule");
///
/// let mut semantics: ClosureSemantics<Value> = ClosureSemantics::new(&grammar);
/// // destructuring the children's meanings
/// semantics.set_rule(and, rule!(|Value::Truth(p), Value::Truth(q)| Value::Truth(*p && *q)));
/// semantics.set_rule(less, rule!(|Value::Number(x), Value::Number(y)| Value::Truth(x < y)));
/// ```
///
/// With a single type of meaning, the arguments can just be names:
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
}
