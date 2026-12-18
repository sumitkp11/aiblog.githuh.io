# Microsoft Foundry Basics
- Foundry provides tools to combine advanced AI capabilities with governance and integration.
- Foundry enables to discover and evaluate models, manage safety and compliance, monitor performance and usage, support workflows where AI agents can take actions.
- It runs on Azure global cloud, integrate with existing Azure services.

## Approaches to take
- Prebuilt tools: Fastest time to value, built-in safety, predictable cost.
- Foundry models: For generative tasks, supports creativity, but with higher cost and latency, requires safety and monitoring
- RAG: Responses must be grounded, improves factual accuracy, reduces incorrect or fabricated information.
- Fine-tuning or custom models: Domain-specific language, high precision for niche tasks, requires curated data.
- Agentic orchestration: multi-step workflow, end-to-end orchestration, added complexity.

## Cost Optimization Strategies
1. Start small with PAYG model for PoCs then scale gradually.
2. Right-size your models to deliver the same business value at a fraction of the cost. Later match model size on complexity of the task.
3. Optimize repetitive tasks
4. Monitor and set alerts using Microsoft Cost Management and Azure Monitor. Keep budgets on track.
5. Get discounts and reserved capacity.

## Foundry RBAC roles:
1. Foundry User
2. Foundry Owner
3. Foundry Account Owner
4. Foundry Project Manager


## Path for new developers:

### Steps:
1. Install 'Foundry Toolkit for VS Code' from "https://marketplace.visualstudio.com/items?itemName=ms-windows-ai-studio.windows-ai-studio".
2. Install Azure Developer CLI (azd) from "https://learn.microsoft.com/en-us/azure/developer/azure-developer-cli/install-azd?tabs=winget-windows%2Cbrew-mac%2Cscript-linux&pivots=os-windows"
3. Install every Foundry extension in one step through the meta-package: azd ext install microsoft.foundry in Command Prompt terminal
4. Install Microsoft Foundry Canvas






## Microsoft Foundry Canvas
- Microsoft Foundry Canvas is a GitHub Copilot App extension that is used to design, configure, test and deploy Foundry hosted agents from a side panel.
- 
