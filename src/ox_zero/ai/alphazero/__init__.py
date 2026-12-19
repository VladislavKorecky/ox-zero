"""The AlphaZero engine: a tree search guided by a policy-value network.

search runs PUCT over an evaluator and needs no PyTorch. encoding and network hold the network
and import PyTorch, so only code that runs a network loads them.
"""
