# Research

What was tried, what came of it, and why the engine is the way it is. [docs/](../docs/) describes the engine as it is now; this folder records how it got there. Nothing here ships with the package.

## What we know

The current answers, each linking to the experiment behind it. This list is the one part of the research that is kept up to date.

None yet.

## Layout

```
research/
  README.md              this page
  experiments/
    0001-short-name/     one experiment: README.md, scripts and result files
  runs/
    name/                one training run: README.md, config, log, ratings and charts
```

Experiments are numbered in the order they start. A run keeps the name of its run directory. The README of either is its entry, and everything else in the folder supports it.

## Experiments

An experiment tests one hypothesis, or several closely related ones. Its entry has these parts:

- **Question:** what we want to know and why, with a link to the ticket it came from.
- **Hypotheses:** what we expect, and for each one the result that would prove it wrong.
- **Method:** what is run, and what the method can't show.
- **Results:** what came out, with the commands that produce it and the runs it used.
- **Conclusion:** the answer to each hypothesis, how sure we are, and what follows from it.
- **Observations:** anything else noticed along the way.

The question, hypotheses and method are written before anything runs, so the results can't shape them.

## Runs

A training run answers no question by itself. Its entry records what happened, and any number of experiments can link to it:

- **Purpose:** why it was started.
- **Setup:** the commit and commands. The settings are in its `config.toml`.
- **What happened:** results, and any interruptions or changes on the machine that affect how to read them.
- **Data:** a link to the run's [raw data](#raw-data) and the SHA-256 hash of its archive.
- **Observations:** anything noticed.

## Raw data

A run's networks, datapoints and evaluation games are too large for git. They are published as one archive in a release of [ox-zero-runs](https://github.com/VladislavKorecky/ox-zero-runs), tagged with the run's name. Release files can be replaced, so the run's entry records the archive's hash.

[ox-zero-weights](https://github.com/VladislavKorecky/ox-zero-weights) is separate: it holds only the networks that ship as [engines](../docs/engines/README.md#weights), and the program downloads from nowhere else. When a run's network ships, the run's entry names its generation and hash.

## Observations

Something found by accident is an observation, not knowledge, until an experiment confirms it. It is written into the entry of the run or experiment where it turned up. If it is worth following, it also gets a ticket. Something noticed outside any run or experiment, such as while playing, goes straight to a ticket.

## From ticket to ticket

1. An idea is a GitHub issue.
2. Starting it creates the experiment's folder, with the question, hypotheses and method.
3. The maintainer reviews that plan and approves it. Nothing runs before then, however short it is, because the method is cheapest to fix here and a run takes over the computer.
4. The experiment runs, and its results and conclusion are written.
5. The conclusion updates [What we know](#what-we-know). It can lead to new tickets, for another experiment or for a change to the engine. What becomes part of the engine is described in docs/, and new facts about the game belong in [oxox-lib](https://github.com/VladislavKorecky/oxox-lib)'s docs.

A normal experiment takes about an hour of computing. A much longer one has to be worth it, and its plan says why.

## Frozen entries

An entry is frozen once it is finished and merged, even if it turns out to be wrong, because later choices may rest on it. A new experiment corrects it, and the only change to the old entry is a line at its top that links to the new one.
