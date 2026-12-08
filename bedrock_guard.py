import json
import sys

class BedrockIAMCostGuard:
    """
    Simulates IAM permission checks and token-based cost estimation 
    for Amazon Bedrock Runtime to prevent common pitfalls discussed in the article.
    """
    def __init__(self, region: str, role_policies: list):
        self.region = region
        self.role_policies = role_policies
        # Standard pricing approximation per 1,000 tokens (e.g., Claude 3 Haiku/Sonnet style)
        self.pricing_table = {
            "us-east-1": {"input": 0.00025, "output": 0.00125},
            "eu-central-1": {"input": 0.00030, "output": 0.00150}
        }

    def check_iam_permissions(self, model_id: str) -> bool:
        """Trap 1: Wildcard IAM policies vs Resource-level ARN scoping."""
        required_action = f"bedrock:InvokeModel"
        required_resource = f"arn:aws:bedrock:*::foundation-model/{model_id}"
        
        for policy in self.role_policies:
            actions = policy.get("Action", [])
            resources = policy.get("Resource", [])
            
            action_matched = "*" in actions or required_action in actions
            resource_matched = "*" in resources or required_resource in resources or f"arn:aws:bedrock:{self.region}::foundation-model/{model_id}" in resources
            
            if action_matched and resource_matched:
                return True
        return False

    def estimate_cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        """Trap 2: Ignoring regional pricing variance and unbounded context windows."""
        if self.region not in self.pricing_table:
            raise ValueError(f"Region {self.region} pricing not configured or unsupported for GA.")
        
        rates = self.pricing_table[self.region]
        cost = (input_tokens / 1000.0 * rates["input"]) + (output_tokens / 1000.0 * rates["output"])
        return round(cost, 6)

if __name__ == "__main__":
    print("--- AWS Bedrock Runtime GA Guard Simulation ---\n")
    
    # Example insecure vs secure IAM policy setup
    insecure_policy = {"Action": ["bedrock:*"], "Resource": ["*"]}
    secure_policy = {
        "Action": ["bedrock:InvokeModel"],
        "Resource": ["arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"]
    }
    
    guard = BedrockIAMCostGuard(region="us-east-1", role_policies=[secure_policy])
    
    model = "anthropic.claude-3-sonnet-20240229-v1:0"
    has_access = guard.check_iam_permissions(model)
    print(f"[*] IAM Permission Check for '{model}': {'PASSED (Least Privilege)' if has_access else 'FAILED'}")
    
    # Cost estimation calculation avoiding pricing traps
    inp_toks, out_toks = 150000, 45000
    try:
        estimated_cost = guard.estimate_cost(model, inp_toks, out_toks)
        print(f"[*] Estimated Cost in {guard.region} for {inp_toks} in / {out_toks} out tokens: ${estimated_cost}")
    except Exception as e:
        print(f"[!] Cost Error: {e}", file=sys.stderr)
