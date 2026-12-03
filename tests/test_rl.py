import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_policy import PPOAgent, PolicyNetwork


class DummyClassifier(nn.Module):
    """Deterministic stub classifier returning fixed logits per batch row."""

    def __init__(self, fixed_logits: torch.Tensor):
        super().__init__()
        self.fixed_logits = fixed_logits

    def forward(self, input_ids, attention_mask):
        return self.fixed_logits


def test_policy_network_output_shape():
    policy = PolicyNetwork(input_dim=2, hidden_dim=32, num_classes=2)
    states = torch.randn(5, 2)
    out = policy(states)
    assert out.shape == (5, 2)


def test_ppo_select_action_detaches_old_probs():
    policy = PolicyNetwork(input_dim=2, hidden_dim=16, num_classes=2)
    agent = PPOAgent(DummyClassifier(torch.zeros(4, 2)), policy)

    states = torch.randn(4, 2)
    actions, old_probs = agent.select_action(states)

    assert actions.shape == (4, 1)
    assert old_probs.shape == (4, 1)
    assert not old_probs.requires_grad
    assert torch.all((old_probs >= 0.0) & (old_probs <= 1.0))


def test_ppo_compute_reward_values():
    # Preds: [0, 1, 0, 1]
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    agent = PPOAgent(DummyClassifier(logits), PolicyNetwork())

    labels = torch.tensor([0, 0, 0, 0])         # correct: [True, False, True, False]
    adversarial = torch.tensor([True, True, False, False])
    dummy_ids = torch.zeros(4, 5, dtype=torch.long)

    rewards = agent.compute_reward(dummy_ids, dummy_ids, labels, adversarial)
    assert torch.allclose(rewards, torch.tensor([1.5, -1.0, 1.0, 0.0]))


def test_ppo_loss_backpropagates_gradients():
    policy = PolicyNetwork(input_dim=2, hidden_dim=16, num_classes=2)
    agent = PPOAgent(DummyClassifier(torch.zeros(4, 2)), policy, epsilon=0.2)

    states = torch.randn(4, 2)
    actions, old_probs = agent.select_action(states)
    rewards = torch.tensor([1.5, -1.0, 1.0, 0.0])

    new_probs = F.softmax(policy(states), dim=-1).gather(1, actions)
    loss = agent.compute_loss(old_probs, new_probs, rewards)
    loss.backward()

    assert loss.ndim == 0
    assert policy.fc1.weight.grad is not None
    assert policy.fc1.weight.grad.abs().sum().item() > 0