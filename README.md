# ox-zero
An AlphaZero engine that learns to master OXOX through self-play.

## Overview
OXOX is a two-player, zero-sum game of perfect information, similar to tic-tac-toe. It is played on a 12×12 board, and the first player to form the pattern `XOX` or `OXO` in a line wins.

As a newly designed game, OXOX has no established theory: it is not known which moves or strategies are strong. ox-zero is a game engine that learns OXOX from scratch through self-play, with the aim of discovering strong play and making it available for analysis.
