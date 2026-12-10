"""Our step in the authors' session, for the paper engine (docs/spec/07-serving.md, "Engine interface").

Three parts of a frame of the authors' runtime, written again so that the host does less between two launches of the
GPU and never waits for it before the frame's token is sampled: `machine` in the place of their state machine under
our wrappers, `think` in the place of the step of their runner, `tick` in the place of the tick of their session.
Each feeds, samples and sounds what theirs does, to the bit: every value goes through the same operations
(docs/reports/M7-A5-step.md; `saplex.serve.engines.paper_ja.PaperJaEngine.tune` puts theirs back for a comparison).
They read private state of the authors' classes, at the commit of the submodule `third_party/awaken`.

`Hearing` stands in the place of their encoder of the user's audio for a thinker with the streaming ear
(docs/decisions/0099-the-ear-is-a-streaming-student.md): `think` and `tick` then get the ear's vector of the frame
where they get Mimi's codes, and theirs cannot run.
"""

import time

import numpy as np


class Stuck(RuntimeError):
    """No row of the logits can be sampled; the message has what the state machine had read."""


def machine(content, ear, spec, device):
    """The authors' `apply_state_machine` for one conversation at a time, under the content mask `content` and the
    nudge of `ear` (`paper_ja.masked`, `paper_ja.nudged`), as one function with their arguments and their result.

    A silent agent samples among SE and PAD alone, so nothing else of its logits is touched; one that speaks gets
    the mask, the lean of the mask on the token that delegates, the repetition rule, the bias on SS and the legal
    rows in place on one copy. The token that delegates does not enter the history of the repetition rule. The
    tokens that would repeat an n-gram come from an index that grows with the history, where the authors loop
    over all of it.
    """
    import torch
    from duplexaudio.inference.thinker import state_machine as theirs

    resume = [spec.sil_end_id, spec.pad_id]  # what a silent agent may sample (`EventFeed.legal_ids`)
    quiet = torch.tensor(resume, device=device)
    illegal = torch.tensor([spec.pad_id, spec.epad_id, spec.sil_end_id], device=device)  # for one that speaks
    index = {"of": None}

    def repeats(history, n):
        """The tokens that followed the last n - 1 tokens of `history` before."""
        if index["of"] is not history or index["n"] != n:
            index.update(of=history, n=n, read=n - 1, after={})
        for end in range(index["read"], len(history)):
            index["after"].setdefault(tuple(history[end - n + 1 : end]), set()).add(history[end])
        index["read"] = max(index["read"], len(history))
        return index["after"].get(tuple(history[len(history) - n + 1 :]))

    def sample(logits, temperature, chance):
        if temperature <= 0:
            return int(logits.argmax(-1))
        return int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=chance))

    def apply(
        *,
        content_logits,
        feeds,
        hist,
        spec,
        in_user,
        bargein=None,
        temperature=0.0,
        silence_temperature=None,
        speech_temperature=None,
        ss_bias=None,
        se_bias=None,
        rep_control=None,
        generators=None,
    ):
        (feed,), (history,) = feeds, hist
        ear.due = ear.ended(feed.silent)  # asked at every frame: the ear counts them
        if ear.due and ear.bias:
            se_bias = [(se_bias[0] if se_bias else 0.0) + ear.bias]
        if not feed.sampling_now():
            token = int(feed.next_pending())
            return [token], ["pend"], [token]
        logits, chance = content_logits[0], generators[0] if generators is not None else None
        if feed.silent:
            logits = logits[quiet]
            if se_bias is not None:
                logits[0] += float(se_bias[0])
            token = resume[sample(logits, temperature if silence_temperature is None else silence_temperature, chance)]
        else:
            minus = float("-inf")
            logits = logits.masked_fill(content.banned(), minus) if content.on else logits.clone()
            if content.on and content.leans():
                logits[content.row] += content.lean
            if rep_control:
                penalty = float(rep_control.get("rep_penalty", theirs._REP_PENALTY))
                n = int(rep_control.get("no_repeat_ngram", theirs._NO_REPEAT_NGRAM))
                if history and penalty != 1.0:
                    window = int(rep_control.get("rep_window", theirs._REP_WINDOW))
                    rows = torch.tensor(sorted(set(history[-window:])), device=logits.device)
                    seen = logits[rows]
                    logits[rows] = torch.where(seen > 0, seen / penalty, seen * penalty)
                if n > 1 and len(history) >= n - 1 and (again := repeats(history, n)):
                    logits[torch.tensor(sorted(again), device=logits.device)] = minus
            if ss_bias is not None:
                logits[spec.sil_start_id] += float(ss_bias[0])
            logits[illegal] = minus
            try:
                token = sample(logits, temperature if speech_temperature is None else speech_temperature, chance)
            except RuntimeError as error:  # every row is banned: inside a character, by the rule of repetition
                left = int(torch.isfinite(logits).sum())
                raise Stuck(
                    f"{left} rows left to sample: the open character {content._tail!r}, the mask "
                    f"{'on' if content.on else 'off'}, the last word pieces {history[-8:]}, the rule {rep_control}"
                ) from error
        fed, kind = feed.commit(token)
        if kind == "content":
            if not (content.on and token == content.row):  # the token that delegates is no word piece of the reply
                history.append(token)
            if content.on:
                content.push(token)
        return [int(fed)], [kind], [token]

    return apply


class Hearing:
    """The streaming ear of the engine, one step a frame: `encode` gives the vector [1, 1, hidden] that the thinker
    reads for a frame of the user's audio (24 kHz), where the authors' encoder gives Mimi's codes.

    A frame goes through what training hears through, the same functions in the same order: `ear.down` to 16 kHz
    (`duplex_data.user_wave`), then behind the FFT - HOP samples before it `ear.mel` with the floor under the
    largest value so far, and the student under the autocast of training (`thinker_loss.user`; `ear.step` is
    `ear.hear` frame by frame). On a GPU the three are one CUDA graph. `encoder` is the student with every LoRA
    in its weights, `filters` are the mel filters of Whisper's extractor on its device, `mimi` is the Mimi of the
    authors' encoder, which their warm-up asks for.

    `kept` is what a conversation leaves here, of fixed sizes however long it is: the last `ear.KEEP` samples
    at 24 kHz and 240 at 16 kHz, the last 8 mel frames, the largest log-mel value, and of every layer the keys
    and values of the last 103 frames (8.3 s); a CUDA graph holds its own copy of the last frame beside it, and
    what the step made of it. `reset` empties both in place; they are written nowhere. What the thinker itself
    has read of a conversation is not here: the authors' engine clears it when the next one starts."""

    def __init__(self, encoder, filters, mimi):
        import torch

        from saplex.model import ear

        self.encoder, self.mimi, self._filters = encoder, mimi, filters
        self.kept = ear.empty(encoder) | {
            "history": filters.new_zeros(1, ear.KEEP),
            "tail": filters.new_zeros(1, ear.FFT - ear.HOP),
            "peak": filters.new_full((1,), -torch.inf),
        }
        self._step = self._hear
        if filters.is_cuda:
            from moshi.utils.compile import CUDAGraphed

            self._step = CUDAGraphed(self._hear)

    def _hear(self, frame):
        import torch

        from saplex.model import ear

        kept = self.kept
        samples = torch.cat((kept["tail"], ear.down(frame, kept["history"])), 1)
        kept["tail"].copy_(samples[:, -kept["tail"].shape[1] :])
        mel = ear.mel(self._filters, samples, kept["peak"])  # in float32, as training has it
        with torch.autocast(mel.device.type, torch.bfloat16, enabled=mel.is_cuda):  # and the student as there
            return ear.step(self.encoder, mel.to(kept["mel"].dtype), kept)

    def encode(self, frame):
        """The vector of the frame `frame`, float32 [1920]: good until the next call, which writes over it."""
        import torch

        with torch.no_grad():
            return self._step(torch.from_numpy(frame).to(self._filters.device)[None])

    def reset(self):
        """Empty `kept`, step once on silence, which writes over what a CUDA graph holds of the last frame (its
        copy of the frame, the vector, and what is between them), and empty `kept` again."""
        import torch

        for silence in (True, False):
            for name, part in self.kept.items():
                part.fill_(float("-inf")) if name == "peak" else part.zero_()
            if silence:
                with torch.no_grad():
                    self._step(self._filters.new_zeros(1, 1920))  # a frame, as `encode` takes one


def think(runner, heard):
    """One frame of the authors' runner `runner` (`ThinkerRunner.step` and the `step_masked` of their engine): the
    user's frame `heard`, Mimi's codes (a tensor of 8) or the vector of the streaming ear (`Hearing`), gives the
    token that is fed, its kind and the sampled token. What the thinker reads is built from the token of the last
    frame as the host knows it, without a question to the GPU."""
    import torch
    from duplexaudio.inference.thinker import engine as theirs
    from duplexaudio.inference.thinker.trainer_line_loader import NROWS, ROW0

    if runner._g is None:
        raise RuntimeError("begin() before step()")
    engine = runner.eng
    model, (last,) = engine.model, engine._fed
    user = heard if heard.is_floating_point() else model.codes_to_uemb(heard.view(1, 8)).view(1, 1, -1)
    if ROW0 <= last < ROW0 + NROWS:  # a control token: its trained row
        own = model._pin[last - ROW0].to(user.dtype).view(1, 1, -1)
    else:
        own = model.embed_tokens(torch.tensor([[last]], device=user.device))
    hidden = engine._ct.step(model._proj(torch.cat([user, own], -1).float()).to(user.dtype))
    logits = model.agent_head(hidden).float()
    if engine._force_frame0_ss and engine._frame == 0:
        fed, kind, sampled = engine.spec.sil_start_id, "ss", engine.spec.sil_start_id
    else:
        (fed,), (kind,), (sampled,) = theirs.apply_state_machine(
            content_logits=logits,
            feeds=engine._feeds,
            hist=engine._hist,
            spec=engine.spec,
            generators=[runner._g],
            **runner.step_kwargs(runner._prev_silent),
        )
    engine._fed = [fed]
    engine._frame += 1
    runner._prev_silent = engine._feeds[0].silent
    runner.frames += 1
    return fed, kind, sampled


def tick(session, frame):
    """One frame of the authors' session `session` (`DuplexSession.tick`), of the user's audio `frame`. The codes
    of both sides are read for the record once, behind the agent's audio, when the GPU has nothing left to do; the
    text of the token is left to `PaperJaEngine.token_text`. The streaming ear gives no codes of the user: the
    record has eight zeros a frame."""
    import torch
    from duplexaudio.serving.realtime import session as theirs

    session._guard(theirs.OPEN)
    if session.k >= session.cap_frames:
        raise theirs.SessionCapReached(f"session cap of {session.cap_frames} frames reached")
    core, record, timer = session.eng, session.rec, session.timer
    try:
        with torch.no_grad():
            timer.resolve()
            began = time.perf_counter()
            marks = [timer.mark()]
            heard = (np.asarray(frame, np.float32) + session.floor.take(theirs.SPF)).astype(np.float32)
            codes = core.encoder.encode(heard)
            marks.append(timer.mark())
            fed, kind, sampled = core.thinker.step(codes)
            marks.append(timer.mark())
            ch0 = core.feeder(fed)
            at, agent = core.talker.step(ch0)
            marks.append(timer.mark())
            pcm = core.decoder.decode(agent)
            marks.append(timer.mark())
    except Exception as error:
        record.errors.append({"frame": session.k, "type": type(error).__name__, "msg": str(error)[:300]})
        session.state = theirs.FAILED
        raise
    ms = 1000 * (time.perf_counter() - began)
    if codes.is_floating_point():  # the vector of the streaming ear
        user, voice = [0] * 8, agent.tolist()
    else:
        user, voice = torch.stack((codes, agent)).tolist()
    for kept, value in ((record.user, heard), (record.user_codes, user), (record.fed, fed), (record.kinds, kind)):
        kept.append(value)
    for kept, value in ((record.sampled, sampled), (record.ch0, ch0), (record.tick_ms, ms)):
        kept.append(value)
    record.agent_codes[at], record.agent_pcm[at] = voice, pcm
    timer.push(tuple(marks))
    session.n_audio += 1
    session.k += 1
    left = session.cap_frames - session.k
    return theirs.TickOut(session.k - 1, fed, kind, sampled, "", at, pcm, voice == session.sil, ms, left)
