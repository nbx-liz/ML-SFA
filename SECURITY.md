# Security Policy

## Reporting a Vulnerability

Do not open a public issue. Report privately through
[GitHub Security Advisories](https://github.com/nbx-liz/ML-SFA/security/advisories/new) with the steps to reproduce, the
impact, and a suggested fix if you have one.

## Supported Versions

Fixes go into the latest release only.

## Security Considerations

- **Pickle**: fitted estimators are Python objects. Load pickled or `joblib`
  files only from sources you trust.
- **Dependencies**: runtime dependencies declare minimum versions. Dependabot
  proposes updates of the locked development environment.
