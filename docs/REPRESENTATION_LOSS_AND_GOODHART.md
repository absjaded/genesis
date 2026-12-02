# Genesis through representation loss and proxy objectives

Genesis can be understood through a practical question: **what must a representation preserve for the computations built on it to remain useful?**

A system can predict the right label while discarding distinctions that another operation needs. Two representations can organize observations differently while retaining recoverable correspondence. A construction can satisfy exact geometric requirements while its computational value remains an open question. These are different relationships between information, representation and use.

This note connects that perspective to the packaged methods in [README.md](../README.md), [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md), and the [PC-1 proof ledger](PC1_PROOF_LEDGER.md). It is a conceptual synthesis; the evaluation ideas below are proposals for the relevant later stages.

## Representation loss and Goodhart effects

Goodhart effects concern the relationship between a proxy and an intended outcome under optimization. A measure can be informative in an observed setting, yet become misleading when selection or intervention concentrates on improving it. Manheim and Garrabrant distinguish several mechanisms behind this failure, rather than treating every failed metric as the same phenomenon. [Categorizing Variants of Goodhart's Law](https://arxiv.org/html/1803.04585v4)

Representation loss can occur earlier. A mapping can merge states that differ in a way a later computation needs, even when no metric is being optimized. There is also a separate accessibility problem: information may survive in a representation but require an impractical interface to recover or manipulate it.

| Problem | What goes wrong | Genesis example or question |
|---|---|---|
| Loss in representation | A transformation discards a relevant distinction. | Does combining the sources erase source-specific relationships that could matter to an operation? |
| Limited accessibility | The distinction remains, but the permitted computation cannot use it effectively. | Can a bounded interface use the retained structure, or does a large adapter have to learn the useful function itself? |
| Proxy failure under optimization | Improving a selected score ceases to track the intended benefit. | Could optimizing agreement or spectral diversity produce a better score without improving the eventual operation? |
| Unsupported attribution | A useful outcome is assigned to the wrong component. | Did the benefit come from both sources, additional capacity, or the neural teacher's upstream visual representation? |

This distinction keeps the question productive. An invertible coordinate change can alter distances without losing information. A compression can deliberately discard irrelevant details and improve practical learning. Loss matters relative to what the representation must support.

## The Genesis object and its intended use

The current source pair uses TRIBE-v2-predicted cortical features and DINOv2 features for matched images. Their implementations are kept separate from their scientific roles: one supplies structure constrained by human neural responses; the other supplies an ANN-learned representational geometry. Stronger attribution to neural training requires the specified provenance controls.

The intended construction retains selected relationships from both in a joint object $Z$. A later property or operation must be available from $Z$ itself and have an independently evaluated consequence.

```mermaid
flowchart LR
    X[Matched images] --> N[TRIBE-grounded features]
    X --> M[DINOv2 features]
    N -.-> Z[Joint object Z]
    M -.-> Z
    Z -.-> P[Property or operation computed from Z]
    P -.-> Y[Evaluated computational consequence]
```

The solid arrows describe the empirical source setup. The dashed arrows show the construction and operational objectives. Controlled mathematical source families support the construction research; they are distinct from the empirical feature banks.

The central bet is that the sources have enough correspondence to be combined and enough consequential difference for the combination to matter. Preserving a difference keeps an option available. Establishing that the option is useful requires a computation that benefits from it.

## From resemblance to operation-relative accessibility

A crucial shift is moving from static similarity metrics to **operation-relative accessibility**. A representation should expose the relationships and transformations needed by a declared computation through an interface whose complexity, stability and generalization can be evaluated.

That gives the machine side a concrete role. DINOv2 is the current source of learned visual organization; its presence alone cannot establish that a future Genesis state is operationally useful. The question is what the joint object lets a machine system do, and how much machinery is required to do it.

One proposed diagnostic is an interface-capacity comparison. If an increasingly powerful adapter makes every representation perform well, the adapter may account for the apparent benefit. A stronger result would make the relevant operation accessible from $Z$ under conditions where comparably resourced source-only and simple-fusion methods perform worse.

Transformation preservation is another distinct question. For an interface $h$ and declared transformations $T_Z$ and $T_M$, one can ask whether

$$
h(T_Z z)\approx T_M(h(z)).
$$

The relation asks whether transforming and translating give compatible results. It becomes meaningful only after specifying the transformations, error criterion and evaluation inputs. Good pointwise prediction does not supply those choices.

Evidence levels are best read as different claim types rather than a universal theorem that one similarity statistic implies the next. Likewise, reducing a state to a scalar can be entirely appropriate for a scalar decision; it limits the evidence for a richer operational claim when useful distinctions disappear at that interface.

## Construction and productive tension

Asking what a constructor leaves available for later computation — through local geometries, deformation fields, and interaction structures — turns **productive tension** into an operational condition:

> Source disagreement is retained in a form that an operation can inspect or act on. It becomes productive when using that structure produces a confirmed benefit relative to appropriate alternatives.

A difference field such as $d_N(i,j)-d_M(i,j)$ is already computed from both sources. Its existence alone does not establish a useful interaction. Equally, disagreement can reflect noise, incompatible normalizations or an irrelevant nuisance. The construction must make the retained distinction inspectable, and the later experiment must establish why it matters.

Construction must also remain separate from the later functional claim. Source-derived constraints can shape $Z$ while the consequential property and its confirmation remain reserved. Choosing a constructor because it already maximizes the eventual outcome would change the interpretation of a later discovery claim.

This separation is especially relevant to Goodhart effects: an objective used to construct the object should not silently become the only evidence that the object has useful consequences. Construction losses can establish exactly the properties they measure. A later claim needs evidence appropriate to that claim.

## What the existing work contributes

The current results supply substantive pieces of this argument.

| Existing work | What it establishes | Connection to the broader question |
|---|---|---|
| Cross-source learned readout | Matching-image information is recoverable under the historical evaluation protocol. | Geometric difference and recoverability must be measured separately. |
| Coupling removal followed by covariance restoration | Two declared properties can be enforced together in the controlled construction. | Improving one geometric property can leave another requirement unmet; the transformation needs a joint account. |
| Sample-size and scale-selective comparisons | The intervention and local-structure mechanism have measured limits and costs across the tested settings. | A useful correction at one scale or sample size need not preserve everything else. |
| Executable spectral bounds and numerical checks | Specific ideal-model properties and captured numerical executions can be qualified under stated assumptions. | Reliable evidence about a structural property provides a foundation for later interpretation. |

The discovery readout achieved **95.57% Top-1 over 768 held-out queries**, each with 16 candidates from the same dataset-origin group; distractors could include training images. This supports correspondence under that protocol. It does not determine which joint operation will be useful. [Readout methods](TECHNICAL_NOTE.md#cross-representation-readout-and-geometry)

The controlled intervention makes the structural work explicit. With centered features $S$ and controls $Q$, it removes the least-squares component explained by $Q$ and restores a declared covariance $D$:

$$
B=\arg\min_B\|S-QB\|_F^2,\qquad R=S-QB,
$$

$$
C=\frac{R^\top R}{n-1},\qquad T=RC^{-1/2}D^{1/2}.
$$

For full-column-rank $Q$ and positive-definite $C$ and $D$, exact arithmetic gives

$$
Q^\top T=0,\qquad \frac{T^\top T}{n-1}=D.
$$

These are genuine mathematical properties. Zero linear coupling is narrower than independence, and neither property alone establishes downstream utility. The experiments therefore also examine effects on the remaining geometry. [Intervention and comparisons](TECHNICAL_NOTE.md#controlled-shared-component-intervention)

A structural measurement becomes a proxy for usefulness only when it is used to support that further inference. Calling every gate a proxy would obscure the work already done; treating gate success as operational success would overextend it.

## Preservation relative to a computation

A compact mathematical view helps clarify what "new computational ability" can mean.

Let $X$ contain the information available to a fixed deterministic construction, and let $Z=f(X)$. For a target $Y$ and loss $\ell$, define the best achievable decision risk using representation $R$:

$$
\mathcal R^*_{\ell}(R)=\inf_h\mathbb E[\ell(h(R),Y)],
$$

where $h$ ranges over all admissible measurable readouts. If the readouts are unrestricted and have the same available information,

$$
\mathcal R^*_{\ell}(X)\leq\mathcal R^*_{\ell}(Z).
$$

Every computation $h(Z)$ can be performed from $X$ as $h(f(X))$. This elementary composition argument says that a fixed transformation cannot create additional information about $Y$ beyond its complete inputs. It does not say that both representations are equally easy to learn from or compute with.

Genesis's opportunity is in that practical distinction. A useful construction could expose relationships jointly available from the sources in a form that finite data, bounded computation and a simple interface can exploit. It could also support operations that neither source alone supports under the declared conditions. That would be a meaningful capability result without requiring information to appear from nowhere.

The decision-theoretic tradition of comparing experiments by the decisions they support provides a useful perspective on this distinction. Information-bottleneck work makes a related point: relevance is defined relative to another variable, rather than by the amount of information retained in isolation. These are conceptual connections, not claims that Genesis implements either theory's full programme. [Blackwell, Comparison of Experiments](https://digicoll.lib.berkeley.edu/record/112749) · [Tishby, Pereira and Bialek, The information bottleneck method](https://arxiv.org/abs/physics/0004057)

Preserving every distinction is therefore unnecessary. Preserving a distinction becomes justified by the class of operations it supports. Before that class is established, source qualification and controlled construction keep plausible options available while making their costs visible.

## Where proxy failure could enter

Several prospective failure modes follow from this framing:

- **Agreement becomes the destination.** A construction earns a high cross-source similarity score while discarding a difference the intended operation needs.
- **Diversity becomes an end in itself.** Additional dimensions or spectral spread improve a diversity measure while carrying little relevant structure.
- **The interface supplies the result.** An expressive adapter learns the task, and the gain is attributed to the representation feeding it.
- **Search supplies the apparent discovery.** Many constructors, properties or resolutions are tried, and the selected outcome is reported without an adequate confirmation boundary.
- **A useful result receives too broad an explanation.** A joint method helps, but a source-only or upstream-visual control explains the benefit equally well.

These are hypotheses about how evidence could become misleading, not findings that the existing campaign suffered each failure. The source, construction and confirmation distinctions already address parts of this problem.

Using several metrics can reveal trade-offs, but their number alone gives no guarantee. They may share the same blind spot. The useful question is which alternative explanation each measurement or control addresses.

## A future operation that would connect the pieces

The release names adaptive image retrieval as one candidate: use relationships inherited from both sources to change which images count as useful neighbors. That is an illustrative operational test, rather than a commitment made by this note.

For such a test, the chain of evidence would be:

1. **Specify the consequence.** Define what makes a retrieved item useful for the chosen evaluation. Merely reproducing the neighborhood objective used in construction would establish fidelity to that objective.
2. **Keep construction and confirmation separate.** Freeze the constructor under its allowed source-derived criteria. Any later property or operation search needs its own untouched confirmation evidence.
3. **Test the relevant alternatives.** Compare the sources, simple combinations and suitably resourced interfaces. State the data, capacity, compute and search budgets that make the comparison interpretable.
4. **Identify the contribution.** Test whether the claimed benefit depends on the retained structure from both sources, accounting for changes introduced by an ablation. Use the upstream provenance control before attributing an effect specifically to neural training.

The mathematical goal is not to accumulate an unlimited collection of checks. It is to establish one bounded claim: under specified conditions, the joint construction supports a useful operation more effectively than the relevant alternatives, for a reason the evidence can distinguish.

Later autonomous realization introduces another translation boundary. A student that reproduces feature vectors may still change the relationships or operator responses that made $Z$ useful. Removing the construction teachers therefore requires testing retained function as well as geometric fidelity, once a useful property has been established.

## A concise account of the programme

> Genesis studies how to combine neural-derived and vision-model representations while retaining distinctions that could matter computationally. The work has established recoverable correspondence and developed controlled constructions with executable geometric and numerical checks. The next operational question is whether the resulting joint structure can make a useful computation accessible beyond what the individual sources and simple combinations provide under comparable conditions.

The broader insight is that successful representation has several parts: preserving relevant distinctions, making them accessible, and establishing a useful consequence when they are used. Goodhart effects describe one way the connection can fail under optimization. Genesis gives that broader problem a particular pair of sources, a mathematical construction programme and an eventual operational test.
