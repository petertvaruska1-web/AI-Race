import { TEXT_LIMITS, type VersionView, type WorldView } from "@airace/protocol";
import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { Display } from "../bench/Display.tsx";
import { Module } from "../bench/Module.tsx";
import { PushButton } from "../bench/PushButton.tsx";
import { ChatLog, type ChatMessage } from "../components/ChatLog.tsx";
import { Toggle } from "../components/Toggle.tsx";
import { sharedAis } from "../friends.ts";
import { Games } from "../games/Games.tsx";
import { useGuide } from "../guide/store.ts";
import { rivalAis } from "../rivals.ts";
import { go } from "../route.ts";
import { usePlayground } from "../store/playground.ts";
import { useSocket } from "../store/session.ts";
import { InterviewMode } from "../surprises/Interview.tsx";
import { CoachButtons } from "../surprises/Lessons.tsx";

type Thread = { id: string; versionId: string; createdAt: number };
type ThreadData = {
  threadId: string;
  versionId: string;
  waiting: boolean;
  messages: ChatMessage[];
};
type StreamData =
  | { kind: "chunk"; text: string }
  | { kind: "done"; text: string }
  | { kind: "failed"; reason: string };

const [, MAX_CHARS] = TEXT_LIMITS.chatMessage;
export const TOO_LONG = `Keep it under ${MAX_CHARS} characters.`;

/** True when this version and every version before it read no conversations at all. */
export function neverSawConversation(view: WorldView, version: VersionView): boolean {
  const company = view.me.company;
  if (!company) return false;
  for (
    let v: VersionView | undefined = version;
    v;
    v = company.versions.find((x) => x.id === v?.parentId)
  ) {
    const run = company.runs.find((r) => r.id === v?.runId);
    if (!run || run.plan.mix.conversations > 0) return false;
  }
  return true;
}

export function Playground({ view }: { view: WorldView }) {
  const socket = useSocket();
  const versions = view.me.company?.versions ?? [];
  const chosen = usePlayground((s) => s.versionId);
  const setVersion = usePlayground((s) => s.setVersion);
  const rivals = rivalAis(view);
  const rival = rivals.find((r) => r.versionId === chosen) ?? null;
  const friends = sharedAis(view);
  const friend = rival ? null : (friends.find((f) => f.versionId === chosen) ?? null);
  // A rival's or a friend's AI is talked to like your own, by its version id (the server checks
  // it is on sale or shared).
  const version: Pick<VersionView, "id" | "label"> | undefined = rival
    ? { id: rival.versionId, label: `${rival.companyName}'s ${rival.productName}` }
    : friend
      ? { id: friend.versionId, label: `${friend.company.name}'s ${friend.label}` }
      : (versions.find((v) => v.id === chosen) ?? versions.at(-1));
  const own = rival || friend ? null : (versions.find((v) => v.id === version?.id) ?? null);
  const [threads, setThreads] = useState<Thread[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);
  // The terminal follows its newest line: each message, and each piece of a reply as it streams.
  // biome-ignore lint/correctness/useExhaustiveDependencies: follow on each new line or piece
  useEffect(() => {
    end.current?.scrollIntoView?.({ block: "nearest" });
  }, [messages.length, streaming]);
  const [failure, setFailure] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [lastSent, setLastSent] = useState("");
  const [mode, setMode] = useState<"chat" | "games" | "interview">("chat");
  const worldId = view.world.id;

  const loadThreads = useCallback(() => {
    socket
      .query<{ threads: Thread[] }>({ kind: "chatThreads", worldId })
      .then((r) => setThreads(r.threads))
      .catch(() => {});
  }, [socket, worldId]);
  useEffect(loadThreads, [loadThreads]);

  // While the player is here, the world's customer posts wait, so the AI answers them first.
  useEffect(() => {
    socket.inPlayground(worldId);
    const timer = setInterval(() => socket.inPlayground(worldId), 15_000);
    return () => clearInterval(timer);
  }, [socket, worldId]);

  // Follow the open conversation: its stored messages, then the reply as it streams in.
  useEffect(() => {
    if (!threadId) return;
    const off = socket.subscribe(`chat:${worldId}:${threadId}`, (raw) => {
      const data = raw as StreamData;
      if (data.kind === "chunk") setStreaming((s) => (s ?? "") + data.text);
      else if (data.kind === "done") {
        setStreaming(null);
        setMessages((m) => [...m, { role: "ai", text: data.text }]);
      } else {
        setStreaming(null);
        setFailure(data.reason);
      }
    });
    socket
      .query<ThreadData>({ kind: "chatThread", worldId, threadId })
      .then((t) => {
        setMessages(t.messages.map((m) => ({ role: m.role, text: m.text })));
        setStreaming((s) => (t.waiting ? (s ?? "") : null));
      })
      .catch(() => {});
    return off;
  }, [socket, worldId, threadId]);

  async function send(text: string) {
    if (!version) return;
    setFailure(null);
    setLastSent(text);
    setMessages((m) => [...m, { role: "user", text }]);
    setStreaming("");
    const r = await socket.chat(worldId, threadId, version.id, text);
    if (!r.ok) {
      setStreaming(null);
      setMessages((m) => m.slice(0, -1));
      setFailure(r.reason);
      return;
    }
    useGuide.getState().mark(worldId, "chatSent");
    const id = (r.data as { threadId?: string } | undefined)?.threadId ?? null;
    if (id && id !== threadId) {
      setThreadId(id);
      loadThreads();
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    const text = draft;
    setDraft("");
    void send(text);
  }

  function openThread(t: Thread) {
    setFailure(null);
    setStreaming(null);
    setMessages([]);
    setThreadId(t.id);
  }

  if (!version)
    return (
      <Module label="Playground" weight="thin">
        <p className="module__hint">Train your first AI to talk to it here.</p>
        <PushButton
          className="mt-3"
          onClick={() => go({ screen: "world", worldId: view.world.id, tab: "lab" })}
        >
          Open the AI Lab
        </PushButton>
      </Module>
    );
  const tooLong = draft.length > MAX_CHARS;
  const mine = threads.filter((t) => t.versionId === version.id);
  // Games are played with your own AIs (a rival's only as an opponent).
  const player = own ?? versions.at(-1);

  const modes = (
    <Toggle
      legend="Playground mode"
      options={[
        { label: "Chat", value: "chat" },
        { label: "Games", value: "games" },
        { label: "Interview", value: "interview" },
      ]}
      value={mode}
      onChange={setMode}
    />
  );
  if (mode === "interview") {
    return (
      <div className="play-bench">
        {modes}
        <InterviewMode view={view} />
      </div>
    );
  }
  if (mode === "games" && player) {
    return (
      <div className="play-bench">
        {modes}
        <p className="text-xs text-muted">
          {`Playing with ${player.label}. Customer posts are paused while you're here, so your AI answers you faster.`}
        </p>
        <Games view={view} versionId={player.id} />
      </div>
    );
  }

  // The picker's order, as its list shows it: your AIs newest first, then friends', then rivals'.
  const order = [
    ...[...versions].reverse().map((v) => v.id),
    ...friends.map((f) => f.versionId),
    ...rivals.map((r) => r.versionId),
  ];
  const at = order.indexOf(version.id);
  const talkTo = (id: string) => {
    setVersion(id);
    setThreadId(null);
    setMessages([]);
  };
  return (
    <div className="play-bench">
      {modes}
      <div className="play-chat">
        <aside className="play-side">
          <Module label="Talk to" className="play-who">
            <div className="play-picker">
              <PushButton
                variant="quiet"
                aria-label="Previous AI"
                disabled={at <= 0}
                onClick={() => talkTo(order[at - 1] ?? version.id)}
              >
                ‹
              </PushButton>
              <select
                className="display-input play-picker__select"
                aria-label="Talk to"
                value={version.id}
                onChange={(e) => talkTo(e.target.value)}
              >
                <optgroup label="Your AIs">
                  {[...versions].reverse().map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </optgroup>
                {friends.length > 0 && (
                  <optgroup label="Friends' AIs">
                    {friends.map((f) => (
                      <option key={f.versionId} value={f.versionId}>
                        {`${f.company.name}'s ${f.label}`}
                      </option>
                    ))}
                  </optgroup>
                )}
                {rivals.length > 0 && (
                  <optgroup label="Rivals' AIs">
                    {rivals.map((r) => (
                      <option key={r.versionId} value={r.versionId}>
                        {`${r.companyName}'s ${r.productName}`}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
              <PushButton
                variant="quiet"
                aria-label="Next AI"
                disabled={at < 0 || at >= order.length - 1}
                onClick={() => talkTo(order[at + 1] ?? version.id)}
              >
                ›
              </PushButton>
            </div>
            <PushButton
              variant="secondary"
              className="play-new"
              onClick={() => {
                setThreadId(null);
                setMessages([]);
                setStreaming(null);
              }}
            >
              New conversation
            </PushButton>
          </Module>
          <Module label="Conversations" className="play-threads">
            {mine.length === 0 ? (
              <p className="play-note">Your conversations with this AI stay here.</p>
            ) : (
              <Display scroll label="Your conversations" className="play-threads__list">
                <ul>
                  {mine.map((t, i) => (
                    <li key={t.id}>
                      <button
                        type="button"
                        onClick={() => openThread(t)}
                        aria-current={t.id === threadId ? "true" : undefined}
                        className="play-thread"
                      >
                        Conversation {i + 1}
                      </button>
                    </li>
                  ))}
                </ul>
              </Display>
            )}
          </Module>
        </aside>
        <Module
          label={`Talking to ${version.label}`}
          weight="heavy"
          hint="Customer posts are paused while you're here, so your AI answers you faster."
          className="play-terminal"
        >
          {friend && <p className="play-note">Its maker's computer answers your messages.</p>}
          {own && neverSawConversation(view, own) && (
            <p className="play-warn">
              This AI never saw a conversation, so it may just continue your text.
            </p>
          )}
          <Display scroll label="Conversation" className="play-terminal__display">
            {messages.length === 0 && streaming === null && (
              <p className="play-terminal__hint">
                Say something to {version.label}. It answers in its own words.
              </p>
            )}
            <ChatLog
              messages={messages}
              streaming={streaming}
              aiName={version.label}
              {...(own && threadId
                ? {
                    coach: (idx: number) => (
                      <CoachButtons worldId={worldId} threadId={threadId} idx={idx} />
                    ),
                  }
                : {})}
            />
            {messages.length >= 6 && (
              <p className="play-terminal__hint">
                A long conversation is a lot for a small AI to follow. Start a new conversation for
                its best answers.
              </p>
            )}
            <div ref={end} aria-hidden="true" />
          </Display>
          {failure && (
            <div role="alert" className="play-failure">
              {failure}
              {lastSent && (
                <PushButton variant="secondary" onClick={() => void send(lastSent)}>
                  Try again
                </PushButton>
              )}
            </div>
          )}
          <form onSubmit={submit} className="play-type" data-guide="chat-input">
            <textarea
              className="display-input play-type__input"
              aria-label="Your message"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  e.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <PushButton
              type="submit"
              disabled={streaming !== null || tooLong || draft.trim().length === 0}
            >
              Send
            </PushButton>
          </form>
          {tooLong && <p className="play-failure">{TOO_LONG}</p>}
        </Module>
      </div>
    </div>
  );
}
