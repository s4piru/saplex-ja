# 0026 The split check compares the user's speaker, the script family and the parent; the agent's voice is no group

## Context

- Spec 03 splits by group: "speaker including synthetic voice id, script family, augmentation parent, session",
  and its gate "Split leakage (speaker, script family, parent dialogue)" allows 0. Neither says what a record's
  speaker is, and `DialogueMeta` has two voices, `agent_voice` and `user_voice`.
- The agent has two voices at most and starts with one; the users have 200 or more (`design-plan.md` section 5.3,
  "Voice design"). If the agent's voice were a speaker of the check, every dialogue of one agent voice would be
  one group and no second split could exist.
- The plan validates the talker on "150 held-out dialogues" (section 6.3): dialogues that training did not see,
  spoken by the voice it trains.
- The plan names one split, `"split": "train"` (section 5.7); spec 06 has "training, development or the sealed
  final set".
- 4a is made of variants of 3b and 4b mostly of 4a (section 5.6), so a variant can have a variant.

## Decision

- `Entry.speaker` is the user side only. `check_splits` compares three groups: speaker, script family, parent.
- `Entry.parent` is the dialogue that is no variant itself, and a parent that is a variant is reported: with a
  chain, a variant of a variant would be compared with nothing.
- A recording session is no field yet. It becomes the fourth group with the first recordings.
- The splits are `train`, `dev` and `sealed`; a record refuses any other name.

## Consequences

- "Held out" for the talker means unseen scripts and unseen users, never an unseen agent voice. If a second
  agent voice is ever to be held out, `Entry` needs a field for it.
- The text generation (M1-02) has to give every script a family id, and whoever writes a variant passes on the id
  of the dialogue that is no variant.
- Spec 03 ("Manifest and rights register") says all of this; `saplex.datagen.manifest` implements it.

## Status

Accepted for M1-01 by the coding agent. It is no decision that the plan leaves to the owner.
