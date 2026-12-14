# Register MedGraph in MedMemoryBench's AgentManager (src/agent.py).
#
# 1) Add to AgentManager.SUPPORTED_METHODS:
#
#        "medgraph": ("methods.medgraph_agent", "MedGraphAgent"),
#
# 2) Add this branch where the other methods set their parameters:

        if method_key == "medgraph":
            params.update({
                "language": agent_params.get("language", self.dataset_config.language),
                "working_dir": agent_params.get("working_dir"),
                "extract_model": agent_params.get("extract_model"),
                "extract_max_tokens": agent_params.get("extract_max_tokens", 8000),
                "fallback_k": agent_params.get("fallback_k", 4),
                "min_struct_evidence": agent_params.get("min_struct_evidence", 2),
                "use_subject_isolation": agent_params.get("use_subject_isolation", True),
                "use_profile": agent_params.get("use_profile", True),
                "use_state_chain": agent_params.get("use_state_chain", True),
                "use_fallback": agent_params.get("use_fallback", True),
            })
            if self.method_config.embedding:
                params["embedding_provider"] = self.method_config.embedding.provider
                params["embedding_model"] = self.method_config.embedding.model
                if self.method_config.embedding.api_key:
                    params["embedding_api_key"] = self.method_config.embedding.api_key
                if self.method_config.embedding.base_url:
                    params["embedding_base_url"] = self.method_config.embedding.base_url
