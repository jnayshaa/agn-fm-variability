"""Check the TabPFN API key WITHOUT printing it and WITHOUT tabpfn's auto-delete.

Reads the key from $TABPFN_TOKEN (set by env.sh from ~/.config/agnfm/tabpfn_token)
and asks the Prior Labs server two yes/no questions.
Usage:  source $AGN/env.sh && python $AGN/scripts/check_tabpfn_key.py
"""
import os
from tabpfn.settings import settings
from tabpfn.browser_auth import verify_token, check_license_accepted, _get_license_name

key = os.environ.get("TABPFN_TOKEN", "").strip()
print("key found in TABPFN_TOKEN:", bool(key), f"({len(key)} chars)")
if key:
    api = settings.tabpfn.auth_api_url
    print("key valid (server):       ", verify_token(key, api))  # True / False / None=unreachable
    lic = _get_license_name("tabpfn_3_5")
    print(f"license '{lic}' accepted:", check_license_accepted(key, api, lic))
