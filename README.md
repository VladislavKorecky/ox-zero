# ox-zero
An AlphaZero engine that learns to master OXOX through self-play.

## Overview
OXOX is a tic-tac-toe style game played on a 12×12 board. Players try to form the pattern `XOX` or `OXO` in a horizontal, vertical, or diagonal line, and whoever completes one first wins.

The game is new, so nobody knows which moves are good. ox-zero learns that from scratch. The board is large and the game branches quickly, which makes brute-force search impractical, so the engine follows the AlphaZero approach: a neural network guides Monte Carlo Tree Search and improves by playing against itself.

Like a chess engine, ox-zero is a standalone program that talks over a text protocol. GUIs and other front-ends are separate programs that use that protocol; none of them are part of this core.
