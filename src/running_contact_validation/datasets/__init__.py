"""Experimental-dataset handling (DATA-00, issue #56).

Raw C3D files and the real trial manifest live only in the separate private
Git LFS repository ``jeremy-mcculloch/running-contact-validation-data``. This
package holds the *public* side of that arrangement:

* :mod:`.manifest`: the versioned manifest schema (Pydantic), path safety
  rules and the JSON metadata sidecar schema.
* :mod:`.lfs`: Git LFS pointer parsing, a redacting ``git`` runner and the
  classification of git/LFS failures into actionable errors.
* :mod:`.fetch`: selective retrieval of named trials into a verified local
  cache (temporary file, size + SHA-256 check, atomic move).
* :mod:`.inventory`: read-only technical inventory of local C3D files into a
  manifest draft.
* :mod:`.ingest`: the guarded, researcher-run upload workflow.

Nothing here runs automatically: no test, CI job or import touches the
private repository. See ``docs/data_handling.md``.
"""
