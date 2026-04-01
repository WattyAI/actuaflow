Changelog
=========

Version v0.2.0 (pre-1.0)
------------------------

This first release of ActuaFlow includes the following features as of the most recent commits:

- Core GLM wrappers and validation in `actuaflow.glm.models` (BaseGLM, FrequencyGLM, SeverityGLM, TweedieGLM)
- Frequency and severity workflow classes in `actuaflow.freqsev.frequency` and `actuaflow.freqsev.severity`
- Frequency-severity combination in `actuaflow.freqsev.aggregate` including pure premium and factor table support
- Diagnostics utilities in `actuaflow.glm.diagnostics` and `actuaflow.diagnostics.diagnostics`
- Exposure, rating, trending, and portfolio impact analysis helpers in `actuaflow.exposure` and `actuaflow.portfolio`
- Model persistence in `actuaflow.registry.model_store` and event handling in `actuaflow.core.events`
- Strategy pattern for fitting in `actuaflow.core.strategy`
- Data validation and utility functions in `actuaflow.utils`

Recent commit history (summary):

- f4f4e86 phase 1_13 plus tests
- 89830a4 phase 1_12 plus tests
- 0d3e129 phase 1_11 plus tests
- 689a4b8 phase 1_10 plus tests
- bb787b3 phase 1_9 plus tests
- 4d43aed phase 1_8 plus tests
- ce3a5a6 phase 1_7 plus tests
- b916259 phase 1_6 plus tests
- 01343ad phase_1_5 plus test with error
- 3368f6f phase_1_4 fixed errors and docstrings
- 70869b0 phase_1_4 plus tests
- 2fa65c4 phase_1_3 plus tests
- a6a061c phase_1_2 plus testing
- dd210b7 phase_1_1 plus testing
- bb26db1 phase_0-3
- d580c8b phase_0-2
- 4771811 phase_0-1
- d6b8f4d Corrected Read docs
- 8894d50 Corrected Read docs
- 74bb82c Corrected Read docs
- f4c0bae Updated gitignore
- 402c328 Updated gitignore
- 8b97a4a Initial release of ActuaFlow v0.2.0
