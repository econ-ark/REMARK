"""Checking a repository against the files STANDARD.md requires at each tier."""

import re
from pathlib import Path

from yaml import safe_load, YAMLError

TIER_REQUIREMENTS = {
    1: {  # Docker REMARK
        'required': [
            Path('Dockerfile'),
            Path('reproduce.sh'),
            Path('README.md'),
            Path('LICENSE'),
            Path('binder/environment.yml'),
        ],
        'checks': [
            ('README.md', 50, 'README must be ≥50 lines'),
            ('Dockerfile', None, 'Dockerfile must exist'),
        ]
    },
    2: {  # Reproducible REMARK
        'required': [
            Path('Dockerfile'),
            Path('reproduce.sh'),
            Path('README.md'),
            Path('REMARK.md'),
            Path('CITATION.cff'),
            Path('LICENSE'),
            Path('binder/environment.yml'),
        ],
        'checks': [
            ('README.md', 100, 'README must be ≥100 lines'),
            ('Dockerfile', None, 'Dockerfile must exist'),
            ('REMARK.md', None, 'REMARK.md metadata required'),
            ('CITATION.cff', None, 'CITATION.cff required'),
        ]
    },
    3: {  # Published REMARK (LCD)
        'required': [
            Path('Dockerfile'),
            Path('reproduce.sh'),
            Path('README.md'),
            Path('REMARK.md'),
            Path('CITATION.cff'),
            Path('LICENSE'),
            Path('binder/environment.yml'),
        ],
        'checks': [
            ('README.md', 100, 'README must be comprehensive (≥100 lines)'),
            ('Dockerfile', None, 'Dockerfile must exist'),
            ('REMARK.md', None, 'REMARK.md with tier: 3 metadata'),
            ('CITATION.cff', None, 'CITATION.cff with citation info'),
        ]
    }
}

# Optional files for all tiers
OPTIONAL_FILES = [Path('reproduce_min.sh')]

# A Zenodo DOI, bare or as a doi.org link: 10.5281/zenodo.24700728
ZENODO_DOI = re.compile(r'(?:https?://(?:dx\.)?doi\.org/)?(10\.5281/zenodo\.\d+)', re.IGNORECASE)


def citation_doi_warning(path):
    """Return a warning if the CITATION.cff at `path` gives no Zenodo DOI for the repository, else None.

    Only the DOIs the file gives for the software itself count: its top-level `doi`, and any
    `type: doi` entry of its top-level `identifiers`. A DOI anywhere else, such as a reference's or
    `preferred-citation`'s, is the paper's, so a file holding only the journal article's DOI warns.
    """
    try:
        cff = safe_load(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, YAMLError) as e:
        return f'CITATION.cff: could not be read as YAML ({type(e).__name__}), so its DOI was not checked'
    cff = cff if isinstance(cff, dict) else {}
    dois = [cff['doi']] if cff.get('doi') else []
    dois += [i.get('value') for i in cff.get('identifiers') or []
             if isinstance(i, dict) and str(i.get('type', '')).lower() == 'doi' and i.get('value')]
    if any(ZENODO_DOI.fullmatch(str(d).strip()) for d in dois):
        return None
    if dois:
        return (f'CITATION.cff: its DOI ({", ".join(str(d) for d in dois)}) is not a Zenodo DOI '
                '(10.5281/zenodo.N); Tier 3 wants the DOI Zenodo assigned to the release')
    return ('CITATION.cff: No Zenodo DOI in its top-level `doi` (recommended for Tier 3, required for '
            'publication); a DOI elsewhere in the file, such as a reference\'s, is not the repository\'s. '
            'At the tag Zenodo archived this is expected: ZENODO-GUIDE.md adds the DOI in a later commit')


def lint_repo(local, tier=2, include_optional=False):
    """Check the repository at `local` against a tier. Returns (errors, warnings)."""
    local = Path(local)
    requirements = TIER_REQUIREMENTS[tier]['required']
    checks = TIER_REQUIREMENTS[tier]['checks']
    messages = []
    warnings = []

    # Check required files
    for req in requirements:
        if not local.joinpath(req).exists():
            messages.append(f'missing {req}')

    # Perform additional checks
    for filename, min_lines, message in checks:
        filepath = local / filename
        if filepath.exists():
            if min_lines and filename.endswith('.md'):
                try:
                    with open(filepath, 'r') as f:
                        lines = len([l for l in f.readlines() if l.strip()])
                    if lines < min_lines:
                        messages.append(f'{filename}: {lines} lines < {min_lines} required')
                except Exception as e:
                    warnings.append(f'{filename}: Could not count lines - {e}')

        # Check for tier specification in Tier 3 (DOI now optional/recommended)
        if tier == 3:
            if filename == 'CITATION.cff' and filepath.exists():
                warning = citation_doi_warning(filepath)
                if warning:
                    warnings.append(warning)

            if filename == 'REMARK.md' and filepath.exists():
                try:
                    with open(filepath, 'r') as f:
                        content = f.read()
                        if 'tier: 3' not in content.lower() and 'tier:3' not in content.lower():
                            warnings.append('REMARK.md: Should specify "tier: 3"')
                except Exception:
                    pass

    # Check for optional files
    if include_optional:
        for opt in OPTIONAL_FILES:
            if not local.joinpath(opt).exists():
                warnings.append(f'optional: {opt} not found')

    return messages, warnings
