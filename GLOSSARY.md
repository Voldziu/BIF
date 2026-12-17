# BIF

Reproduction and extension of "Bayesian Importance of Features" (arXiv:2010.13872): explaining a frozen model by learning how important each input feature is to its predictions.

## Language

**Importance network**:
A network that reads one instance and outputs an importance score for each of its features, giving an instance-wise explanation of the frozen model.
_Avoid_: Selector, switch network

### Images

**Patch**:
A square block of neighbouring pixels that share one importance score; patches do not overlap and together cover the image.
_Avoid_: Block, tile, superpixel

**Patch size**:
The side length of a **Patch** in pixels, so a patch size of 4 means 4x4 patches.
_Avoid_: Patch area, granularity

**Receptive field**:
The set of image pixels that can influence the score an **Importance network** gives to one **Patch**.
_Avoid_: Window, context

### Evaluation

**Label leak**:
An **Importance network** revealing the class through which features it selects, not through the values of those features.
_Avoid_: Leakage, class leak

**Evaluator classifier** (klasyfikator oceniający):
A classifier that sees the pixels of the kept **Patch**es together with which patches were kept, trained on masks drawn independently of the image so that the position of the kept patches tells it nothing about the class.
_Avoid_: Post-hoc classifier (that one is trained on full images), EVAL-X model

**Content sufficiency** (wystarczalność treści):
The accuracy of the **Evaluator classifier** against the true label when only the patches an **Importance network** selects are kept, so a **Label leak** cannot raise it.
_Avoid_: Post-hoc accuracy, eACC

**Faithfulness to g** (wierność względem g):
How much the frozen model g changes its answer, relative to its own answer on the full image, when the patches an **Importance network** selects are removed.
_Avoid_: Deletion accuracy, ROAR
