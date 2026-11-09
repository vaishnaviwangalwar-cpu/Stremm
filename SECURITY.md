# Security

Stremm changes what a production system serves, so please treat the following as known
limits and report anything beyond them.

## Known limits

* **Pickle.** Model artefacts in the registry are pickled. Loading a pickle can run code. Only
  use a registry directory that you control.
* **Operator API.** `/control/*` is off unless an operator key is configured and uses a shared
  key in a header. It is a development-grade guard. Put real authentication in front of it.
* **Poisoned data.** The gate and validator can be passed by poisoned or adversarial data. There
  is no dedicated defence yet. Use approval mode (`require_approval=True`) for high-stakes use.
* **Statistical guarantee.** The promotion test assumes independent observations. Streams are
  not independent, so the stated error bound is a design guideline.

## Reporting a vulnerability

Please do not open a public issue. Email the maintainers at `[security contact to be added]`
with a description and steps to reproduce. We aim to acknowledge reports within a week.
