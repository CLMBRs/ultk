# C-RASP / $K_t[\#]$ via Scan Algebra — Cleaned Notes

Cleaned transcript of an exchange with an AI assistant (Google AI mode). UI text, source cards, disclaimers and the closing follow-up questions have been removed. The user's prompts are kept as section headings. The math has been converted to Markdown LaTeX, but the content itself has **not** been checked.

---

## 1. Parallel scan algebra (background)

A **parallel scan** (prefix sum) takes a sequence $[x_0, \dots, x_{n-1}]$ and a binary operator $\oplus$, and computes all partial reductions:

- **Inclusive scan:** $[x_0,\ x_0 \oplus x_1,\ \dots,\ x_0 \oplus \cdots \oplus x_{n-1}]$
- **Exclusive scan:** $[e,\ x_0,\ x_0 \oplus x_1,\ \dots,\ x_0 \oplus \cdots \oplus x_{n-2}]$

The algebraic structure (semigroup or monoid) is what lets sequential $O(N)$ prefix computation be parallelized to $O(\log N)$ depth.

### Algebraic requirements

- **Associativity (semigroup):** $(a \oplus b) \oplus c = a \oplus (b \oplus c)$. This is the only essential requirement. It allows tree-based reduction of sub-ranges.
- **Identity (monoid):** $a \oplus e = e \oplus a = a$. Needed for exclusive scans and for padding to powers of two.
- **Commutativity is not required.** Operand order is preserved, so matrix multiplication, function composition, etc. can be scanned.

### Lifting non-associative recurrences into monoids

| Application | Recurrence | Lifted element | Associative operator |
|---|---|---|---|
| Linear recurrence / SSMs (Mamba) | $h_t = A_t h_{t-1} + b_t$ | $(A_t, b_t)$ | $(A_2,b_2)\oplus(A_1,b_1) = (A_2A_1,\ A_2b_1 + b_2)$ |
| Horner's rule | $p_t = p_{t-1}x + c_t$ | $(x, c_t)$ | $(a_2,b_2)\oplus(a_1,b_1) = (a_2a_1,\ a_2b_1+b_2)$ |
| Segmented scan | reset sum when $f_t = 1$ | $(v_t, f_t)$ | $(v_2,f_2)\oplus(v_1,f_1) = (f_2\ ?\ v_2 : v_1+v_2,\ f_1 \lor f_2)$ |
| Finite state machines | $s_t = \delta(s_{t-1}, x_t)$ | $T_t : S \to S$ | composition $T_2 \circ T_1$ |
| Hamiltonian flows | symplectic step $\Phi_t$ | Lie group generator | flow composition $\Phi_2 \circ \Phi_1$ |

### Algorithms

- **Hillis–Steele / Kogge–Stone:** span $\log_2 N$, work $O(N\log N)$.
- **Blelloch / Brent–Kung:** up-sweep and down-sweep, work $O(N)$, span $2\log_2 N$.

---

## 2. Using scan algebra for axiomatization and expressive power of C-RASP / $K_t[\#]$

> *User:* I want to prove results about C-RASP or the closely related logic $K_t[\#]$ (TL[#]), whose basic operator counts prefixes. I view it algebraically as operations on the prefix tree over an alphabet, where the main operation is a scan. Can what is known about scans algebraically help with axiomatization and expressive power?

The core operator $\overleftarrow{\#}[\phi]$ computes a prefix sum over a Boolean stream. It is a prefix scan over $(\mathbb{N}, +, 0)$ interleaved with pointwise threshold and Boolean predicates.

### Expressive power via iterated wreath products

Classical Krohn–Rhodes theory decomposes into finite simple groups and the flip-flop $U_2$, and characterizes LTL via Schützenberger. That theory does not apply directly here:

- **Unbounded counting is infinite.** A scan over $(\mathbb{N},+,0)$ or $(\mathbb{Z},+,0)$ yields an infinite syntactic monoid.
- **Flip-flops are not expressible.** C-RASP cannot express $U_2$, which corresponds to temporal *Since*. So it misses some regular languages while capturing some non-regular ones (e.g. Dyck-1).

The response credits Yang et al. (2026), *Algebraic Decomposition Theory for Transformer Length Generalization*, with replacing Krohn–Rhodes atoms by **iterated wreath products of $\mathbb{Z}$**, using Krebs-style typed monoids:

- **Scan nesting = wreath-product depth.** Each layer of $\overleftarrow{\#}$ corresponds to a wreath product (cascade) with $\mathbb{Z}$. Pointwise threshold and Presburger predicates act as the typing map between layers.
- **Regular fragment.** A regular language is C-RASP-definable iff its syntactic monoid divides an iterated wreath product of $\mathbb{Z}$. The response says this can be decided in polynomial time.
- **Prefix-tree view.** A depth-$k$ formula defines a tree-indexed transducer whose transitions factor into $k$ cascaded $\mathbb{Z}$-scans.

### Axiomatization angles

- **Cocycle / crossed-homomorphism identity.** Splitting a prefix $uv$ gives $S(uv) = S(u) + \Phi_u(S(v))$, where $\Phi_u$ is the threshold/counting context accumulated along $u$.
- **Depth 1.** Single-layer scans map strings to Parikh vectors in $\mathbb{N}^{|\Sigma|}$. Depth-1 $K_t[\#]$ then reduces to quantifier-free Presburger arithmetic over prefix Parikh images, plus prefix monotonicity $t(x) \le t(xy)$.
- **Barriers (claimed).** At depth $\ge 2$, iterated scans can encode two-counter (Minsky) machines. Validity/satisfiability then becomes undecidable or $\Pi^0_1$-complete.

### Proof strategies

1. **Communication complexity via cut decomposition.** A scan over $uv$ passes only $O(\log|u|)$ bits across the cut (the prefix counts). This yields lower bounds and depth separations.
2. **Typed monoid morphisms.** Treat a formula as a typed morphism whose target depends on the cumulative count vector. Expressive equivalence then becomes mutual division of typed transformation semigroups.
3. **Forest algebra lift.** Enrich Bojańczyk–Walukiewicz forest algebra (horizontal and vertical monoids) with $\mathbb{Z}$-counting registers along branches.

---

## 3. Does Yang et al. (2026) go beyond regular languages?

> *User:* My understanding is that the wreath products in Yang et al. 2026 characterize which *regular* languages are in C-RASP. Do they have more general expressivity results? My goal is a fully general characterization and/or an axiomatization.

**Answer: no.** Yang et al. characterize only $\mathsf{C\text{-}RASP} \cap \mathsf{REG}$. A general algebraic characterization and a complete axiomatization of $K_t[\#]$ both remain open.

- Their machinery (iterated wreath products $\mathrm{wpc}(\mathbb{Z})$) models all C-RASP computation. The decision theorem, however, needs a finite syntactic monoid to test division, so it is restricted to $\mathsf{REG}$.
- Claimed general statement: $L \in$ C-RASP iff $L$ is recognized by a finite-depth cascade of $\mathbb{Z}$-counters with semilinear (Presburger) accepting sets. *(Stated, not proven.)*

### Routes to a general characterization

- **Eilenberg-type theory for typed or infinite monoids.** Show that a language is in C-RASP iff its syntactic typed morphism factors through a finite-depth wreath product of $(\mathbb{Z},+)$ with Presburger-definable types.
- **Presburger-enriched prefix-tree algebra.** Treat a formula as a transduction $T : \Sigma^* \to \mathbb{Z}^k$ and characterize its image via semilinear sets and piecewise-linear scan invariants.
- **Circuit connection.** C-RASP sits strictly inside uniform $\mathsf{TC}^0$, roughly in majority/threshold logic over $<$ without BIT or multiplication.

### Axiomatization routes

The response claims that because depth $\ge 2$ can encode Minsky machines, no r.e. sound and complete axiomatization exists for full $K_t[\#]$. Two positive directions:

1. **Depth-1 / flat fragments.** Combine Presburger arithmetic axioms with prefix-tree step axioms: $0 \le \#_\phi(xa) - \#_\phi(x) \le 1$ and $\#_\phi(\varepsilon) = 0$.
2. **Equational theory of the scan operator.**
   - Scan-composition (wreath) axioms relating nested scans to semidirect actions on $\mathbb{Z}^k$.
   - The cut-concatenation (cocycle) law $S(uv) = S(u) + \tau_{S(u)}(S(v))$.

---

## 4. Framework: Presburger-typed monoids on the prefix tree

### Presburger-typed monoid

A tuple $\mathcal{M} = (M, T, \tau, \mathcal{P})$:

- $M$: **action monoid** (built from $(\mathbb{Z}^k, +)$ for C-RASP).
- $T$: **type/state space** of prefix valuations (typically $\mathbb{Z}^k$ or $\mathbb{N}^k$).
- $\mathcal{P}$: **guard algebra**, the Boolean algebra of semilinear (Presburger) subsets of $T$.
- $\tau : \Sigma \times T \to M$: **typed step function**, subject to the *finite guard constraint*: each $\tau(a,-)$ takes finitely many values, each with a fiber in $\mathcal{P}$.

**Scan morphism.** Given an initial state $t_0$:
$$[\![\mathcal{M}]\!](\varepsilon) = t_0, \qquad [\![\mathcal{M}]\!](wa) = [\![\mathcal{M}]\!](w)\cdot\tau\big(a, [\![\mathcal{M}]\!](w)\big).$$

### Scan wreath product $\mathcal{M}_2 \wr_{\mathcal{P}} \mathcal{M}_1$

Nesting $\overleftarrow{\#}[\phi]$ corresponds to taking a guarded wreath product of an inner $\mathcal{M}_1 = (M_1, T_1, \tau_1, \mathcal{P}_1)$ with a new $\mathbb{Z}$-counter. Fix a guard $G \in \mathcal{P}_1$ (the truth set of $\phi$). Then:

1. $T = T_1 \times \mathbb{Z}$.
2. $M = M_1 \ltimes \mathbb{Z}^{T_1}$ ($M_1$ acts on $f : T_1 \to \mathbb{Z}$ by shifting arguments).
3. $\tau(a, (t_1, c)) = \big(\tau_1(a, t_1),\ \mathbf{1}_G(t_1\cdot\tau_1(a, t_1))\big)$.

**Claimed correspondence theorem.** $L$ is definable in $K_t[\#]$ / C-RASP with counting depth $d$ iff there exist a $d$-fold iterated Presburger wreath product $\mathcal{W}_d = \mathbb{Z} \wr_{\mathcal{P}} \cdots \wr_{\mathcal{P}} \mathbb{Z}$ and $F \in \mathcal{P}_d$ with $L = \{w : [\![\mathcal{W}_d]\!](w) \in F\}$.

### Typed cocycle identity

Lift $\tau$ from letters to words with a summary transformation:
$$\Phi_\varepsilon(t) = e_M, \qquad \Phi_{ua}(t) = \Phi_u(t)\cdot\tau\big(a,\ t\cdot\Phi_u(t)\big).$$
Then for all $u, v$:
$$\Phi_{uv}(t) = \Phi_u(t)\cdot\Phi_v\big(t\cdot\Phi_u(t)\big).$$

- **Syntactic typed congruence:** $u \sim_{\mathcal{M}} v \iff \forall t\in T,\ \Phi_u(t) = \Phi_v(t)$. For $\mathcal{W}_d$, $t \mapsto \Phi_u(t)$ is piecewise constant with semilinear pieces.
- **Myhill–Nerode analogue (claimed).** $L \in$ C-RASP iff $\sim_L$ is refined by the kernel of some finite-depth $\mathcal{W}_d$.

### How the framework serves each goal

| Goal | Strategy |
|---|---|
| General expressivity | Study the syntactic Presburger step-cocycle $\Phi_u : \mathbb{Z}^k \to \mathbb{Z}^k$. Prove closure and decomposition theorems for piecewise-constant Presburger actions. |
| Inexpressibility / depth lower bounds | Use the cocycle identity plus Ramsey / Presburger cell decomposition to find prefixes $u_1, u_2$ that land in the same cell for all extensions. |
| Axiomatization | Axiomatize the equational theory of Presburger-guarded cocycles. At depth 1: Presburger arithmetic plus $\Phi_{ua}(t) = \Phi_u(t) + \mathbf{1}_G(t\cdot\Phi_u(t))$. |

---

## 5. Worked example: Dyck-1

Let $\Sigma = \{a, b\}$ with $a = ($ and $b = )$. Dyck-1 needs two scan layers:

1. **Blind scan:** the balance $\Delta(w) = \#_a(w) - \#_b(w)$.
2. **Guarded scan:** the number of prefixes with $\Delta < 0$.

$w \in$ Dyck-1 iff the final balance is $0$ and the violation count is $0$.

### Construction of $\mathcal{W}_2$

- **Layer 1:** $T_1 = \mathbb{Z}$, $M_1 = (\mathbb{Z},+)$, $\tau_1(a,\cdot) = +1$, $\tau_1(b,\cdot) = -1$. This layer is blind (an ordinary homomorphism).
- **Guard:** $G = \{t_1 < 0\}$.
- **Layer 2:** $T = \mathbb{Z}^2$ with initial state $(0,0)$,
  $$\tau(a,(t_1,t_2)) = (+1,\ \mathbf{1}_{t_1+1<0}), \qquad \tau(b,(t_1,t_2)) = (-1,\ \mathbf{1}_{t_1-1<0}),$$
  and accepting set $F = \{(0,0)\}$.

### The cocycle $\Phi_u$

Let $\Delta(u)$ be the net balance and $\mu(u) = \min_{0\le i\le|u|}\Delta(u_{1..i}) \le 0$. Then $\Phi_u(t_1,t_2) = (\Delta(u), k_u(t_1))$, where
$$k_u(t_1) = \big|\{1\le i\le |u| : \Delta(u_{1..i}) < -t_1\}\big|.$$
$\Phi_u$ is independent of $t_2$ and is a piecewise-constant step function of $t_1$ with at most $|u|+1$ pieces:

- a **safe zone** $t_1 \ge -\mu(u)$, where $k_u = 0$;
- a **partial-violation zone**;
- a **saturated zone**, where every step violates and $k_u = |u|$.

### Checking the cocycle identity

Take $u = abb$ and $v = aab$.

- $u$: $\Delta(u) = -1$, prefix balances $[+1, 0, -1]$, $\mu(u) = -1$. So $\Phi_u(0,0) = (-1, 1)$.
- Shifted state entering $v$: $(-1, 1)$.
- $v$ starting from balance $-1$: the balances are $0, 1, 0$, with no violations. So $\Phi_v(-1,1) = (+1, 0)$.
- Total: $\Phi_{uv}(0,0) = (0, 1) \notin F$. This is correct, since $abbaab \notin$ Dyck-1.

### Observations

1. The syntactic monoid of Dyck-1 is the (infinite) bicyclic monoid. Yet every $\Phi_u$ in $\mathcal{W}_2$ is a finite-piece semilinear staircase function of $t_1$.
2. **Depth 1 fails.** Depth-1 cocycles are constant in $t$, so they identify $ab$ and $ba$. But $a(ab)b \in$ Dyck-1 while $a(ba)b \notin$ Dyck-1.
3. **General principle (claimed).** Each layer integrates (scans) indicators of semilinear regions of the lower-layer state. C-RASP would then be exactly the languages whose syntactic prefix-tree action factors into a tower of monotone, unit-step Presburger cocycles.

---

## 6. Cell-decomposition lemma and lower bounds

### Lemma (uniform cell partition for suffix cocycles)

For a depth-$d$ $\mathcal{W}_d$ on $\mathbb{Z}^k$ and a finite suffix set $V$, there is a finite partition $\mathbb{Z}^k = C_1 \sqcup \cdots \sqcup C_m$ into Presburger cells (linear inequalities $\mathbf{a}\cdot t \ge b$ and congruences $\mathbf{a}\cdot t \equiv r \pmod q$) such that:

1. **Cell invariance:** each $v \in V$ has a constant cocycle on each cell, $\Phi_v \equiv \gamma_{v,j}$ on $C_j$.
2. **Bounded complexity:** $m$ and the hyperplane coefficients depend only on $\mathcal{W}_d$ and $\max_{v\in V}|v|$, not on the length of the prefix.

### Ramsey / fooling-set argument

1. Choose prefixes $U = \{u_i\}$ and suffixes $V = \{v_j\}$ with $u_iv_j \in L \iff i = j$ (or $i \le j$).
2. Fix a finite $V_N \subseteq V$ and take the cell partition for $V_N$.
3. Each $u_i$ sends $t_0$ to $s_i = t_0 + \Phi_{u_i}(t_0)$. By pigeonhole, two prefixes $u_p \ne u_q$ have $s_p, s_q$ in the same cell. Refine the partition so that $F$-membership after each $v \in V_N$ is also cell-constant, using Ramsey's theorem when $|v_j|$ grows.
4. Then $u_pv_p \in L \iff u_qv_p \in L$, which contradicts the fooling property.

### Claimed applications

| Language | In C-RASP? | Claimed reason |
|---|---|---|
| $a^nb^nc^n$ | Yes (depth 2) | Layer 1 tracks $(\#_a,\#_b,\#_c)$. Layer 2 counts out-of-order violations. All constraints are linear. |
| $(ab)^*$ | No (any depth) | $(ab)^i$ moves along a ray, and Presburger cells are ultimately periodic along rays, so they cannot separate the alternation once padded with neutral blocks $c^r$. |
| Dyck-2 | No (any depth) | $\mathcal{W}_d$ reaches $O(n^k)$ states on length-$n$ prefixes, versus the $2^n$ stack histories that must be separated. |
| Depth hierarchy | Depth $d+1$ > depth $d$ | Nesting balanced checks forces $d+1$ integration layers. $d$ layers give $O(n^d)$ regions and cannot resolve $O(n^{d+1})$ threshold crossings. |

### Link to axiomatization

- The cell-decomposition lemma is the semantic dual of Presburger quantifier elimination.
- For flat or bounded-reversal fragments, the reachable set is semilinear, so validity reduces to Presburger arithmetic.
- For unrestricted depth $\ge 2$, reachability can simulate 2-counter machines, giving $\Pi^0_1$-hardness (claimed).

---

## 7. Provenance: summary of Yang et al. or new material?

> *User:* Is this a summary of the Yang et al. decomposition paper, or new material?

The assistant said the material is its **own synthesis**:

- **From the literature:**
  - Iterated wreath products of $\mathbb{Z}$ / typed monoids for $\mathsf{C\text{-}RASP}\cap\mathsf{REG}$ (Yang et al. 2026, building on Krebs).
  - The depth hierarchy and the $O(n^d)$ counting-capacity bounds (attributed to Yang & Chiang 2024 and "Huang et al. 2025" / *Knee-Deep in C-RASP*).
- **New synthesis (not from any paper):**
  - Presburger-typed monoids with piecewise-constant 1-cocycles over $\mathbb{Z}^k$.
  - The uniform cell-decomposition lemma packaged with the typed cocycle identity.
  - The Ramsey cut-game template.

---

## 8. Formal proof of the cell-decomposition lemma

### Definitions

- $\mathcal{P}_k$ is the Boolean algebra of Presburger subsets of $\mathbb{Z}^k$: Boolean combinations of half-spaces $H_{\mathbf{a},b} = \{\mathbf{a}\cdot t \ge b\}$ and congruences $C_{\mathbf{a},r,q} = \{\mathbf{a}\cdot t \equiv r \pmod q\}$.
- A **Presburger partition** is a finite family of disjoint non-empty sets in $\mathcal{P}_k$ covering $\mathbb{Z}^k$. The common refinement is $\Pi_1 \vee \Pi_2 = \{C\cap D \ne\emptyset\}$.
- **Affine pullback:** $S - \delta = \{t : t+\delta\in S\}$. $\mathcal{P}_k$ is closed under pullbacks, since $\mathbf{a}\cdot(t+\delta)\ge b \iff \mathbf{a}\cdot t \ge b - \mathbf{a}\cdot\delta$ (and likewise for congruences). Pulling back a partition preserves its cardinality.

### Theorem

Let $\mathcal{W}_d$ have state space $\mathbb{Z}^k$ with $k \ge d$. For every $L \ge 0$ there is a finite Presburger partition $\Pi^{(d)}_L$ such that:

1. For every $v \in \Sigma^{\le L}$ and every cell $C$, $\Phi_v$ is constant on $C$ (with value $\gamma_{v,C}$).
2. For every $F \in \mathcal{P}_k$, there is a refinement $\widetilde\Pi^{(d)}_L$ on whose cells the truth value of $t + \Phi_v(t) \in F$ is constant, for every $v \in \Sigma^{\le L}$.

### Proof

**Base case ($d = 1$).** $\tau_1(a,t) = \delta_a$ does not depend on $t$, so $\Phi_v = \sum_i \delta_{v_i}$ is constant and $\Pi^{(1)}_L = \{\mathbb{Z}^k\}$. For (2), take the common refinement of the partitions $\{F - \Phi_v,\ \mathbb{Z}^k\setminus(F-\Phi_v)\}$ over the finitely many $v \in \Sigma^{\le L}$.

**Inductive step ($d-1 \to d$).** Write $t = (t', c) \in \mathbb{Z}^{k-1}\times\mathbb{Z}$, so that
$$\tau_d(a,(t',c)) = \Big(\tau_{d-1}(a,t'),\ \mathbf{1}_{G_a}\big(t' + \tau_{d-1}(a,t')\big)\Big),\qquad G_a \in \mathcal{P}_{k-1}.$$
This does not depend on $c$, so partitions lift via $C \mapsto C\times\mathbb{Z}$. Now induct on the suffix length $\ell$:

- **$\ell = 0$:** $\Phi_\varepsilon = \mathbf{0}$, so $\Pi_0 = \{\mathbb{Z}^k\}$.
- **$\ell - 1 \to \ell$, with $v = aw$:** by the cocycle identity, $\Phi_{aw}(t) = \tau_d(a,t) + \Phi_w(t + \tau_d(a,t))$.
  - Let $\Pi_{\text{step}}$ be a partition of $\mathbb{Z}^{k-1}$ on which every $\tau_d(a,\cdot)$ is constant. Take the common refinement of $\Pi^{(d-1)}_1$ (where $\tau_{d-1}(a,t') = \delta_{a,C}$) with the pullbacks $\{G_a - \delta_{a,C},\ \text{complement}\}$.
  - Let $\Delta_{a,B}$ be the value of $\tau_d(a,\cdot)$ on $B\times\mathbb{Z}$, and define
    $$\Pi^{(d)}_\ell = \Pi^{(d)}_{\ell-1} \vee \bigvee_{a\in\Sigma}\bigvee_{B\in\Pi_{\text{step}}}\big\{(B\times\mathbb{Z})\cap(D - \Delta_{a,B}) : D \in \Pi^{(d)}_{\ell-1}\big\}.$$
  - On any cell $E$: $E \subseteq B\times\mathbb{Z}$, so $\tau_d(a,t) = \Delta_{a,B}$. Also $t + \Delta_{a,B}$ lies in a single $D$, where $\Phi_w \equiv \gamma_{w,D}$. Hence $\Phi_{aw} \equiv \Delta_{a,B} + \gamma_{w,D}$ on $E$.
  - The partition is finite because $\Sigma$, $\Pi_{\text{step}}$ and $\Pi^{(d)}_{\ell-1}$ are finite.

Part (2) follows as in the base case. $\blacksquare$

### Parallel-hyperplane rigidity

The normal vectors $\mathbf{a}$ of the cell hyperplanes come from a fixed finite set determined by the guards $G_a$, independent of $L$. Only the offsets $b$ shift, by multiples of $\Delta_{a,B}$. So as $L\to\infty$ the arrangement stays **parallel**: a periodic grid of strips and cones. The response offers this as the reason C-RASP cannot compute nonlinear relations such as $xy = z$.

---

## 9. An axiomatization of $K_t[\#]$ based on rigidity

Plan: a sound calculus for the full logic, complete on depth 1 and on "crossing-bounded" fragments. The response claims that full depth $\ge 2$ can encode Minsky machines, so no complete r.e. system exists.

### Two-sorted syntax on the prefix tree

- **Formulas:**
  $$\phi ::= \top \mid p_a \mid \neg\phi \mid \phi\land\psi \mid \ominus\phi \mid \textstyle\sum_i c_i\tau_i \ge b \mid \sum_i c_i\tau_i \equiv r \pmod q$$
  Here $p_a$ means "$w$ ends in $a$" and $\ominus$ is the strong *Yesterday* operator.
- **Counting terms:**
  $$\tau ::= 0 \mid 1 \mid \tau_1 + \tau_2 \mid \overleftarrow{\#}[\phi], \qquad [\![\overleftarrow{\#}[\phi]]\!](w) = |\{u \preceq w : u \ne \varepsilon,\ u\models\phi\}|.$$

### Axiom system $\mathsf{Ax}(K_t[\#])$

**Group A — Presburger arithmetic.**
- Quantifier-free Presburger axioms over terms: abelian monoid, discrete linear order ($0<1$, $\tau_1\le\tau_2 \lor \tau_2+1\le\tau_1$), congruence rules for $\equiv_q$.
- Propositional tautologies and integer linear reasoning (Fourier–Motzkin / Gomory cuts).

**Group B — Prefix-tree structure.**
1. **Root:** $\mathrm{Root} \leftrightarrow \neg\ominus\top$.
2. **Alphabet partition:** $\neg\mathrm{Root} \to \bigvee_a(p_a \land \bigwedge_{b\ne a}\neg p_b)$ and $\mathrm{Root} \to \bigwedge_a \neg p_a$.
3. **Deterministic predecessor:** $\ominus(\phi\to\psi)\to(\ominus\phi\to\ominus\psi)$ and $\neg\mathrm{Root}\to(\ominus\neg\phi\leftrightarrow\neg\ominus\phi)$.
4. **Prefix induction:** $(\mathrm{Root}\to\phi)\land(\ominus\phi\to\phi)\to\phi$.

**Group C — Scan-cocycle axioms.**
1. **Local recurrence:**
   - $\mathrm{Root}\to\overleftarrow{\#}[\phi] = 0$
   - $\neg\mathrm{Root}\land\phi\to\overleftarrow{\#}[\phi] = \ominus(\overleftarrow{\#}[\phi]) + 1$
   - $\neg\mathrm{Root}\land\neg\phi\to\overleftarrow{\#}[\phi] = \ominus(\overleftarrow{\#}[\phi])$
2. **Unit step:** $\neg\mathrm{Root}\to 0 \le \overleftarrow{\#}[\phi] - \ominus(\overleftarrow{\#}[\phi]) \le 1$. Trajectories move by $\{0,1\}^k$ vectors, so hyperplanes cannot be jumped over.
3. **Inclusion–exclusion:**
   - $\overleftarrow{\#}[\bot] = 0$
   - $\overleftarrow{\#}[\phi\lor\psi] + \overleftarrow{\#}[\phi\land\psi] = \overleftarrow{\#}[\phi] + \overleftarrow{\#}[\psi]$
   - $\neg\mathrm{Root}\to\overleftarrow{\#}[\top] = \ominus(\overleftarrow{\#}[\top]) + 1$ (length).

**Group D — Cell-constancy (cut transfer).** Let $\mathbf{x}$ be the tuple of all sub-terms of depth $<d$, and let $\mathrm{Cell}_C(\mathbf{x})$ be a cell formula from $\Pi^{(d)}_L$. For $v \in \Sigma^{\le L}$, define the $v$-step forward assertion by $\ominus^{-\varepsilon}\psi = \psi$ and $\ominus^{-aw}\psi = \ominus^{-w}(p_a\to\psi)$. Axiom schema:
$$\mathrm{Cell}_C(\mathbf{x}) \to \ominus^{-v}\big(\mathbf{x}' = \mathbf{x} + \gamma_{v,C}\big).$$

### Claimed soundness and relative completeness

- **Crossing-bounded fragment.** For every nested guard $\mathbf{a}\cdot\mathbf{x}\ge b$ inside a scan, the sign of the drift $\mathbf{a}\cdot\Delta$ changes at most $B$ times along any branch. This is meant to correspond to Ibarra-style reversal-bounded behavior.
- **Theorem (claimed).**
  1. Sound at every depth.
  2. Sound, complete and decidable for depth 1 and for crossing-bounded fragments.
- **Proof strategy:**
  1. **Normal form.** Use Groups C and D to rewrite into Presburger constraints on the state vector $\mathbf{x}(w)$.
  2. **Semilinear reachability.** With fixed normals, unit steps and bounded crossings, the reachable set $\mathcal{R}(\mathcal{W}_d)$ is effectively semilinear (via Ibarra).
  3. **Presburger reflection.** Prove $\mathrm{Reach}(\mathbf{x})$ by prefix induction. Then reduce validity to $\forall\mathbf{x}\,(\mathrm{Reach}(\mathbf{x})\to\tilde\psi(\mathbf{x}))$, which Group A proves.

---

## 10. Dyck-1 in the axiomatization

### Encoding

- $n_a := \overleftarrow{\#}[p_a]$ and $n_b := \overleftarrow{\#}[p_b]$.
- $V := \overleftarrow{\#}[n_a < n_b]$.
- $\mathrm{Dyck}_1 := (n_a = n_b)\land(V = 0)$.

### Lemma 1: $\vdash (V=0)\to(n_a\ge n_b)$

1. By C.1: $\neg\mathrm{Root}\land(n_a<n_b)\to V = \ominus V + 1$.
2. By prefix induction with C.1 and C.2: $V \ge 0$ everywhere.
3. Hence $\neg\mathrm{Root}\land(n_a<n_b)\to V\ge1$. The contrapositive handles non-root nodes.
4. At the root, $n_a = n_b = 0$. $\blacksquare$

### Lemma 2: concatenation closure via Group D

For a fixed $v$ with $\Delta_v$ and $\mu(v) = \min_{1\le i\le|v|}\Delta(v_{1..i})$, the axis splits into $C_{\text{safe}}(v) = \{t_1 \ge -\mu(v)\}$ and $C_{\text{viol}}(v)$. Group D gives
$$(n_a - n_b \ge -\mu(v)) \to \ominus^{-v}\big(V' = V \land n_a'-n_b' = (n_a-n_b)+\Delta_v\big).$$
If $v\in$ Dyck-1, then $\Delta_v = 0$ and $\mu(v)\ge0$. So $\mathrm{Dyck}_1(u)\to\ominus^{-v}(V'=0\land n'_a-n'_b=0)$, i.e. $\mathrm{Dyck}_1(uv)$.

### Why Dyck-1 is in the complete fragment

- $V$ increments on the strict half-space $t_1\le -1$. Touching $t_1 = 0$ is not a crossing, so $(ab)^n$ is harmless.
- **Claimed reachable set:**
  $$\mathcal{R} = \{(t_1,t_2) : (t_2 = 0 \land t_1\ge0) \lor (t_2\ge1\land t_1\ge -t_2)\}.$$
- **Claimed inductive invariant:**
  $$\mathrm{Inv} := (V=0\land n_a\ge n_b)\lor(V\ge1\land n_a-n_b\ge -V).$$
  It holds at the root. The step case is checked by cases on $a$ and $b$. With $\vdash\mathrm{Inv}$ and realizability of every point of $\mathcal{R}$, Presburger completeness finishes the proof.

### Boundary with 2-counter machines

- In Dyck-1, every step in the bad region increments $V$, so $t_2$ is tied linearly to excursion depth.
- In contrast, counting isolated zero-crossings, e.g. $\overleftarrow{\#}[n_a = n_b \land \ominus(n_a > n_b)]$, lets $t_2$ grow without $t_1$ moving.
- The response claims that pairing two such bounce counters gives a non-semilinear reachable set (encoding $t_3 = t_1t_2$), and that this is where incompleteness enters.

---

## 11. Eilenberg-style characterization for all of C-RASP

### Presburger-graded recognizer $(\Phi, F)$ for $L$

- **Registers:** $T = \mathbb{Z}^k$ with $t_0 = \mathbf{0}$.
- **Cocycles:** $\Phi : \Sigma^* \to \mathrm{Func}_{\mathrm{Pres}}(\mathbb{Z}^k,\mathbb{Z}^k)$ satisfying
  - the **cocycle law** $\Phi_{uv}(t) = \Phi_u(t) + \Phi_v(t + \Phi_u(t))$;
  - the **unit-step condition** $\Phi_a(t)\in\{0,1\}^k$, up to fixed basis constants.
- **Acceptance:** $F\in\mathcal{P}_k$ with $u\in L \iff t_0+\Phi_u(t_0)\in F$.

**Syntactic cocycle monoid.** Let $u\sim_\Phi v \iff \forall t,\ \Phi_u(t) = \Phi_v(t)$. Then $\mathcal{C}(\Phi) = \{\Phi_u\}$ is a monoid under the twisted product
$$(\Phi_u\circledast\Phi_v)(t) = \Phi_u(t) + \Phi_v(t + \Phi_u(t)).$$
When the cocycles are constant in $t$, this reduces to the ordinary syntactic monoid.

### Conditions singling out C-RASP

1. **Piecewise-constant steps:** each $\Phi_a$ takes finitely many values, each with a Presburger fiber.
2. **Triangular stratification:** $\mathbb{Z}^k = \mathbb{Z}^{r_1}\times\cdots\times\mathbb{Z}^{r_d}$, where block $j$ of $\Phi_a$ depends only on blocks $<j$. Block 1 is constant (a Parikh scan).
3. **Presburger acceptance.**

### Theorem (claimed)

Let $\mathbf{WPC}_d(\mathbb{Z})$ be the class of twisted cocycle monoids generated by finitely many piecewise-constant Presburger step maps with a depth-$\le d$ stratification.

1. **Characterization.** $L$ is C-RASP / $K_t[\#]$-definable with depth $\le d$ iff it is recognized by some $\Phi$ with $\mathcal{C}(\Phi)$ in, or dividing (via a Presburger surjection), a member of $\mathbf{WPC}_d(\mathbb{Z})$.
2. **Variety closure.** The recognized languages are closed under:
   - Boolean operations;
   - inverse letter-to-letter morphisms;
   - left and right quotients.
3. **Reduction to the regular case.** For $L \in \mathsf{REG}$, projecting onto the finite action on $\sim_L$-classes recovers Yang et al.'s condition: $M(L)$ divides an iterated wreath product of $\mathbb{Z}$.

### Quotient closure

- **Left quotient:** $uw\in L\iff \Phi_u(\mathbf{0}) + \Phi_w(\Phi_u(\mathbf{0}))\in F$. This just shifts the initial state to $c_u = \Phi_u(\mathbf{0})$.
- **Right quotient:** by the cell lemma, $\Phi_u \equiv \gamma_{u,j}$ on cells $C_j$, so
  $$wu\in L \iff \Phi_w(\mathbf{0})\in\bigcup_j\big(C_j\cap(F-\gamma_{u,j})\big) \in \mathcal{P}_k.$$

### Open questions identified

1. **Intrinsic characterization (no stratification witness).** When is an arbitrary piecewise-constant Presburger cocycle conjugate, via a $\mathrm{GL}_k(\mathbb{Z})$ or Presburger bijection, to a triangular one? Suggested angle: acyclicity or nilpotency of the guard-dependency graph.
2. **Canonical minimal cocycle.** Is there a minimal-depth syntactic cocycle for $L$, unique up to Presburger isomorphism on the reachable cone $\mathcal{R}(\Phi)$? This would be the analogue of the minimal syntactic monoid.
