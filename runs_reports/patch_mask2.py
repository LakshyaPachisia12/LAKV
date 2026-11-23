def patch(path, pairs):
    s = open(path, encoding='utf-8').read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:60], s.count(old))
        s = s.replace(old, new)
    open(path, 'w', encoding='utf-8').write(s)


patch('lakv/evaluator.py', [
    ("from lakv.cache_corruption import (CONFIG_SUFFIX_RE, is_corruption_mode, uses_length_matched_donor)",
     "from lakv.cache_corruption import (CONFIG_SUFFIX_RE, is_corruption_mode, split_maskzero,\n"
     "                                   uses_length_matched_donor)"),
    ("    base_name, audit_mode = cfg_name, \"none\"\n    corr = CONFIG_SUFFIX_RE",
     "    cfg_name, _maskzero = split_maskzero(cfg_name)  # opt-in \"_maskzero\" suffix: handled in _build_pipeline\n"
     "    base_name, audit_mode = cfg_name, \"none\"\n    corr = CONFIG_SUFFIX_RE"),
    ("        base_name, pool_key, audit_mode, nopass = parse_audit_config_name(cfg_name)\n        receiver_sees_passages = not nopass\n",
     "        base_name, pool_key, audit_mode, nopass = parse_audit_config_name(cfg_name)\n        receiver_sees_passages = not nopass\n"
     "        maskzero = split_maskzero(cfg_name)[1]\n"
     "        if maskzero and (base_name != \"A\" or not (audit_mode == \"mismatched\" or is_corruption_mode(audit_mode))):\n"
     "            raise ValueError(f\"{cfg_name!r}: _maskzero is defined only for the A chain with a corruption \"\n"
     "                             f\"(_audit_real_*/_audit_lm_*) or _audit_mismatched audit mode.\")\n"),
    ("        preset.causal_audit_mode = audit_mode\n",
     "        preset.causal_audit_mode = audit_mode\n        preset.mask_modified_positions = maskzero\n"),
])
patch('run.py', [
    ("    needs_audit_pool = any(c.endswith(\"_audit_mismatched\") for c in args.configs)",
     "    from lakv.cache_corruption import split_maskzero\n"
     "    needs_audit_pool = any(split_maskzero(c)[0].endswith(\"_audit_mismatched\") for c in args.configs)"),
])
print('ok')
