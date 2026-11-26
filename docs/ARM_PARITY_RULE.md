# Arm parity rule

Declared 2026-11-26, before the arm-parity audit (`logs/ARM_PARITY.md`) was written or any
difference was looked for.

> Arms may differ only in the cache content at the relay point. Any other difference in tokens,
> prompt text, special tokens, decoding processors, stop rules or token budgets is a confound and
> must be either removed or reported.

How this is applied:

- "Arm" means one condition of one experiment (for example real, none, wrong, zeroed, random,
  padded, or the text relay).
- "The cache content at the relay point" means the key/value tensors handed to the receiver, and
  nothing else about the receiver's input or decoding.
- A difference that is removed is fixed in code and the affected results are rerun. A difference
  that is reported is named in the paper next to every claim it could affect.
- This rule does not say which results are right. It says which comparisons are clean.
