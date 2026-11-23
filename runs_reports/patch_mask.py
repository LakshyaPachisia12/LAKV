p = 'lakv/pipeline.py'
s = open(p, encoding='utf-8').read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)


rep("    audit_donor_seed: int = 0\n",
    "    audit_donor_seed: int = 0\n"
    "    # Opt-in (default off): hide the positions a corruption audit zeroed/padded\n"
    "    # from attention (mask=0) in the receiving hops. See\n"
    "    # lakv/cache_corruption.py::hidden_mask_from_log. Config suffix \"_maskzero\".\n"
    "    mask_modified_positions: bool = False\n")

rep("""                    self.last_run_audit_logs.append({"agent_idx": agent_idx, **audit_log})

                injected_kv_tuple = decompressed
""", """                    self.last_run_audit_logs.append({"agent_idx": agent_idx, **audit_log})
                    if self.config.mask_modified_positions:
                        hidden_now = hidden_mask_from_log(
                            audit_log, carried=hidden_carry, device=self.device)
                        self.last_run_audit_logs[-1]["mask_n_hidden"] = int(hidden_now.sum().item())

                injected_kv_tuple = decompressed
""")

rep("""        q_key = make_key(question)
        self.last_run_offset_logs = []""", """        q_key = make_key(question)
        hidden_now: Optional[torch.Tensor] = None     # opt-in mask (mask_modified_positions)
        hidden_carry: Optional[torch.Tensor] = None
        if self.config.mask_modified_positions and self.config.use_offset_correction:
            raise ValueError("mask_modified_positions is not supported with offset correction")
        self.last_run_offset_logs = []""")

rep("""            injected_kv_tuple: Optional[tuple] = None
            if self._should_inject_kv(""", """            injected_kv_tuple: Optional[tuple] = None
            hidden_now = None
            if self._should_inject_kv(""")

rep("""                    receiver_prompt_len=input_ids.shape[1],
                    capture_confidence=self.config.capture_confidence,
                )""", """                    receiver_prompt_len=input_ids.shape[1],
                    capture_confidence=self.config.capture_confidence,
                    hidden_positions=hidden_now,
                )""")

rep("""                    max_new=self.config.intermediate_max_new_tokens,
                    position_offset=pending_position_offset,
                    receiver_prompt_len=input_ids.shape[1],
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                hop_latency""", """                    max_new=self.config.intermediate_max_new_tokens,
                    position_offset=pending_position_offset,
                    receiver_prompt_len=input_ids.shape[1],
                    hidden_positions=hidden_now,
                )
                if hidden_now is not None:
                    # this hop's output cache = [injected | prompt | generated]; the
                    # hidden prefix stays hidden for the next hop (real_* arms only)
                    hidden_carry = torch.nn.functional.pad(
                        hidden_now, (0, int(raw_kv_tuple[0][0].shape[2]) - int(hidden_now.shape[0])), value=False)
                else:
                    hidden_carry = None
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                hop_latency""")

rep("""        receiver_prompt_len: Optional[int] = None,
        capture_confidence: bool = False,
    ) -> Tuple[str, Optional[ConfidenceStats]]:""", """        receiver_prompt_len: Optional[int] = None,
        capture_confidence: bool = False,
        hidden_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[str, Optional[ConfidenceStats]]:""")

rep("""        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len),
            dtype=torch.long, device=self.device,
        )

        # Step 1 — Prime""", """        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len),
            dtype=torch.long, device=self.device,
        )
        gen_extra = {}
        if hidden_positions is not None:
            attention_mask, gen_extra = self._apply_hidden_mask(
                attention_mask, hidden_positions, cache_seq_len, position_offset)

        # Step 1 — Prime""")

rep("""                handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new_tokens - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=capture_confidence,
                        **self.config.generation_kwargs,""", """                handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                if hidden_positions is not None:
                    handoff_mask, gen_extra = self._apply_hidden_mask(
                        handoff_mask, hidden_positions, cache_seq_len, position_offset, full_len=cur_pos + 1)
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new_tokens - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=capture_confidence,
                        **gen_extra,
                        **self.config.generation_kwargs,""")

rep("""        position_offset: int = 0,
        receiver_prompt_len: Optional[int] = None,
    ) -> tuple:
        \"\"\"Like _generate_intermediate but also returns""", """        position_offset: int = 0,
        receiver_prompt_len: Optional[int] = None,
        hidden_positions: Optional[torch.Tensor] = None,
    ) -> tuple:
        \"\"\"Like _generate_intermediate but also returns""")

rep("""        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len),
            dtype=torch.long, device=self.device,
        )
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                past_key_values=cache,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
                output_hidden_states=True,""", """        attention_mask = torch.ones(
            (1, cache_seq_len + prompt_len),
            dtype=torch.long, device=self.device,
        )
        gen_extra = {}
        if hidden_positions is not None:
            attention_mask, gen_extra = self._apply_hidden_mask(
                attention_mask, hidden_positions, cache_seq_len, position_offset)
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                past_key_values=cache,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
                output_hidden_states=True,""")

rep("""                handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        **self.config.generation_kwargs,""", """                handoff_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device)
                if hidden_positions is not None:
                    handoff_mask, gen_extra = self._apply_hidden_mask(
                        handoff_mask, hidden_positions, cache_seq_len, position_offset, full_len=cur_pos + 1)
                with torch.no_grad():
                    gen_out = self.model.generate(
                        input_ids=first_token,
                        past_key_values=running_cache,
                        attention_mask=handoff_mask,
                        max_new_tokens=max_new - 1,
                        use_cache=True,
                        return_dict_in_generate=True,
                        **gen_extra,
                        **self.config.generation_kwargs,""")

rep("""    def _generate(
        self,""", """    def _apply_hidden_mask(self, mask, hidden, cache_len, position_offset, full_len=None):
        \"\"\"Opt-in only. Zero `mask` on the injected-cache positions flagged in `hidden`
        (bool [cache_len]). Returns (mask, extra_generate_kwargs). For a generate() handoff
        (full_len given) the extra kwargs carry explicit position_ids: generate() otherwise
        derives positions from mask.cumsum, which would shift every decoded token's RoPE
        position down by the number of hidden positions.\"\"\"
        if position_offset != 0:
            raise ValueError("hidden-position masking is not supported with a position offset")
        if int(hidden.shape[0]) != cache_len:
            raise ValueError(f"hidden mask length {int(hidden.shape[0])} != injected cache length {cache_len}")
        mask = mask.clone()
        mask[0, :cache_len][hidden.to(mask.device)] = 0
        extra = {}
        if full_len is not None:
            extra["position_ids"] = torch.arange(full_len, device=mask.device).unsqueeze(0)
        return mask, extra

    def _generate(
        self,""")

rep("from lakv.causal_audit import KVAuditPool, apply_causal_audit",
    "from lakv.cache_corruption import hidden_mask_from_log\nfrom lakv.causal_audit import KVAuditPool, apply_causal_audit")
open(p, 'w', encoding='utf-8').write(s)
print('ok')
