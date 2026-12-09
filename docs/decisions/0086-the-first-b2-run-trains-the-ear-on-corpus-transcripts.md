# 0086 The first B2 run trains the ear on the transcripts of the corpus (M7-B2)

Decided by the lead under the owner's standing delegation.

- **Choice:** the first B2 run continues stage 1a from ear D with the transcript loss on J-CHAT windows, the corpus transcripts (reazonspeech-nemo-v2 output) as targets, mixed with Common Voice and ReazonSpeech windows that keep their own sentences (J-CHAT 0.75, the others 0.25).
- **Reason:** the plan names the native-ear thinker as the teacher and a match at the end of a window; a transcript target is a match at the end of a window by construction and needs no teacher pass. The teacher's representation is the one change of matching that gate 2 allows if this does not help.
- **Undo:** train with a teacher's targets instead (a teacher pass over the windows, then a loss on the window end).
- Targets are recognizer output, not a reference: a CER against them is relative (`cer-jchat-dev`).
