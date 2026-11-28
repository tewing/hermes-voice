"""Conversation agent backed by a Hermes profile."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any, Literal

from homeassistant.components import conversation
from homeassistant.const import MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er, llm
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from . import HermesConfigEntry
from .cleanup import VoiceChunker, clean_for_voice
from .client import HermesError, HermesRateLimitError, HermesTimeoutError, TextDelta, ToolEvent
from .const import (
    CONF_AVOID_NAME,
    CONF_DISPLAY_NAME,
    CONF_FALLBACK_MESSAGE,
    CONF_IDLE_RESET_MINUTES,
    CONF_LATE_REPLY_AFTER,
    CONF_LATE_REPLY_PHRASE,
    CONF_SEND_TIME,
    CONF_SESSION_MODE,
    CONF_STREAM,
    CONF_TIMEOUT,
    CONF_USER_KEY,
    CONF_VOICE_CLEANUP,
    CONF_VOICE_INSTRUCTION,
    CONF_WORKING_PHRASE,
    DEFAULT_DISPLAY_NAME,
    DEFAULT_LATE_REPLY_PHRASE,
    DEFAULT_OPTIONS,
    DOMAIN,
    LATE_REPLY_MAX_SECONDS,
    LOGGER,
    MAX_HEADER_LEN,
)
from .screen import ScreenHub, async_get_hub

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    entry: HermesConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the conversation entity."""
    async_add_entities([HermesConversationEntity(entry)])


def time_context(now: datetime) -> str:
    """One line telling Hermes the local date and time, e.g. for "what time is it?"."""
    hour = now.hour % 12 or 12
    when = f"{now:%A}, {now:%B} {now.day}, {now.year}, {hour}:{now:%M} {'AM' if now.hour < 12 else 'PM'}"
    zone = getattr(now.tzinfo, "key", None) or now.tzname() or "local time"
    return f"Current local date and time: {when} ({zone})."


def with_notes(text: str, notes: list[str]) -> str:
    """The user's words, after this turn's context notes in brackets (the time, the recipe, video mode)."""
    lines = [f"[{n}]" for n in notes if n.strip()]
    return "\n".join([*lines, "", text]) if lines else text


def render_user_key(template: str, user_id: str | None, device_id: str | None) -> str | None:
    """Expand the user_key option. Empty -> no header. Placeholders: {user_id}, {device_id}."""
    template = (template or "").strip()
    if not template:
        return None
    value = template.replace("{user_id}", user_id or "anonymous").replace(
        "{device_id}", device_id or "nodevice"
    )
    value = "".join(ch for ch in value if ch.isprintable())
    return value[:MAX_HEADER_LEN] or None


class HermesConversationEntity(conversation.ConversationEntity):
    """Send each turn to Hermes with a stable session id."""

    _attr_has_entity_name = True
    _attr_name = None

    def __init__(self, entry: HermesConfigEntry) -> None:
        """Initialize."""
        self.entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.data.get(CONF_DISPLAY_NAME, DEFAULT_DISPLAY_NAME),
            manufacturer="Nous Research",
            model="Hermes Agent profile",
            entry_type=DeviceEntryType.SERVICE,
        )

    @property
    def supports_streaming(self) -> bool:
        """Streaming lets Home Assistant start speaking before the whole reply is written."""
        return bool(self._opt(CONF_STREAM))

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Hermes handles any language its model handles."""
        return MATCH_ALL

    def _opt(self, key: str) -> Any:
        return self.entry.options.get(key, DEFAULT_OPTIONS[key])

    async def async_added_to_hass(self) -> None:
        """Register as an agent."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)
        if hub := async_get_hub(self.hass):
            hub.agent_ids.add(self.entity_id)

    async def async_will_remove_from_hass(self) -> None:
        """Unregister."""
        conversation.async_unset_agent(self.hass, self.entry)
        if hub := async_get_hub(self.hass):
            hub.agent_ids.discard(self.entity_id)
        await super().async_will_remove_from_hass()

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Send the new user message to Hermes and return its reply."""
        hub = async_get_hub(self.hass)
        if hub and (
            said := hub.video_command(user_input.device_id, user_input.text)
            or hub.cook_command(user_input.device_id, user_input.text)
        ):
            # "video mode", "stop video"; "next step", "back", "step 4"... while a recipe is open on this
            # device: answered at once.
            if self._opt(CONF_VOICE_CLEANUP):
                said = clean_for_voice(said, bool(self._opt(CONF_AVOID_NAME))) or said
            return await self._say_now(user_input, chat_log, said)
        data = self.entry.runtime_data
        user_id = user_input.context.user_id
        session_id = await data.sessions.async_resolve(
            mode=self._opt(CONF_SESSION_MODE),
            conversation_id=chat_log.conversation_id,
            device_id=user_input.device_id,
            user_id=user_id,
            idle_reset_minutes=float(self._opt(CONF_IDLE_RESET_MINUTES)),
        )
        if hub:
            # After tap to correct, Home Assistant starts a new conversation: keep Hermes' thread.
            session_id = hub.take_retry(user_input.device_id) or session_id
            hub.sessions[user_input.device_id] = session_id
        # Hermes puts the system message ahead of the conversation history, so anything that changes from
        # turn to turn there (the clock, the recipe step, video mode) makes the model re-read the whole
        # history instead of reusing its prompt cache. Those lines ride on the user's message instead.
        system_parts = [self._opt(CONF_VOICE_INSTRUCTION) or ""]
        if user_input.extra_system_prompt:
            system_parts.append(user_input.extra_system_prompt)
        system_prompt = "\n".join(p for p in system_parts if p.strip()) or None
        notes = []
        if self._opt(CONF_SEND_TIME):
            notes.append(time_context(dt_util.now()))
        if hub and (cooking := hub.cook_context(user_input.device_id)):
            notes.append(cooking)
        if hub and (watching := hub.video_context(user_input.device_id)):
            notes.append(watching)

        request = {
            "model": data.model,
            "user_text": with_notes(user_input.text, notes),
            "system_prompt": system_prompt,
            "session_id": session_id,
            "user_key": render_user_key(self._opt(CONF_USER_KEY), user_id, user_input.device_id),
            "request_timeout": self._request_timeout(),
        }
        screen = _Screen(async_get_hub(self.hass), user_input.device_id)
        screen.start(user_input.text)
        if self._opt(CONF_STREAM):
            async for _content in chat_log.async_add_delta_content_stream(
                user_input.agent_id, self._stream_deltas(request, session_id, screen, user_input.device_id)
            ):
                pass
            screen.done()
            return conversation.async_get_result_from_chat_log(user_input, chat_log)

        try:
            reply = await data.client.async_chat(**request)
            screen.delta(reply.text)
            text = reply.text
            if self._opt(CONF_VOICE_CLEANUP):
                text = clean_for_voice(text, bool(self._opt(CONF_AVOID_NAME))) or text.strip()
        except HermesError as err:
            self._log_failure(err, session_id)
            screen.error(err)
            text = self._opt(CONF_FALLBACK_MESSAGE)
        screen.done()

        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(agent_id=user_input.agent_id, content=text)
        )
        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _say_now(
        self, user_input: conversation.ConversationInput, chat_log: conversation.ChatLog, text: str
    ) -> conversation.ConversationResult:
        """Answer without Hermes, the same way a Hermes reply is given (streamed when streaming is on)."""
        if self._opt(CONF_STREAM):

            async def deltas() -> AsyncIterator[conversation.AssistantContentDeltaDict]:
                yield {"role": "assistant"}
                yield {"content": text}

            async for _content in chat_log.async_add_delta_content_stream(user_input.agent_id, deltas()):
                pass
        else:
            chat_log.async_add_assistant_content_without_tools(
                conversation.AssistantContent(agent_id=user_input.agent_id, content=text)
            )
        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    def _late_reply_after(self) -> float:
        """Seconds before a slow streamed turn is handed back; 0 when late replies are off."""
        return float(self._opt(CONF_LATE_REPLY_AFTER) or 0) if self._opt(CONF_STREAM) else 0.0

    def _request_timeout(self) -> float:
        timeout = float(self._opt(CONF_TIMEOUT))
        # A handed-back turn keeps reading Hermes' stream after Home Assistant's turn has ended.
        return max(timeout, LATE_REPLY_MAX_SECONDS) if self._late_reply_after() else timeout

    def _log_failure(self, err: HermesError, session_id: str) -> None:
        kind = (
            "rate limited"
            if isinstance(err, HermesRateLimitError)
            else "timeout"
            if isinstance(err, HermesTimeoutError)
            else type(err).__name__
        )
        LOGGER.warning("Hermes turn failed (%s, session %s): %s", kind, session_id, err)

    async def _stream_deltas(
        self, request: dict[str, Any], session_id: str, screen: _Screen, device_id: str | None = None
    ) -> AsyncIterator[conversation.AssistantContentDeltaDict | conversation.ToolResultContentDeltaDict]:
        """Turn Hermes' stream into chat log deltas.

        Tools Hermes runs itself are recorded as external tool calls. When a tool starts before
        anything was said, the working phrase is spoken first; text followed by a tool call makes
        the Assist pipeline start text-to-speech right away instead of after the whole reply.

        With late replies on, a turn still running after late_reply_after seconds is handed back
        with the late-reply phrase; the rest of Hermes' answer is announced on the device's
        satellite when it lands (_finish_late).
        """
        whole_sentences = bool(self._opt(CONF_VOICE_CLEANUP))  # the chunker hands on whole sentences
        chunker = VoiceChunker(whole_sentences, bool(self._opt(CONF_AVOID_NAME)))
        working_phrase = (self._opt(CONF_WORKING_PHRASE) or "").strip()
        role: str = "assistant"
        said_anything = False  # in this whole turn
        answer_text = False  # in the current assistant message
        open_tools: dict[str, str] = {}  # tool call id -> tool name
        yield {"role": "assistant"}

        def assistant() -> list[conversation.AssistantContentDeltaDict]:
            nonlocal role, answer_text
            if role == "assistant":
                return []
            role, answer_text = "assistant", False
            return [{"role": "assistant"}]

        def say(text: str) -> conversation.AssistantContentDeltaDict:
            """Content for the current assistant message, one sentence (or chunk) at a time.

            Each piece ends with a blank line. Piper's sentence splitter (Wyoming Piper's
            SentenceBoundaryDetector) treats a sentence as finished only when the next one starts,
            or at a blank line; without it every sentence waited for the next, so speech ran a
            sentence or two behind the text and "One moment." stayed silent until the tool returned.
            """
            nonlocal said_anything, answer_text
            if not whole_sentences:  # voice cleanup off: raw text, as it streams
                sep = " " if answer_text and not text[:1].isspace() else ""
                said_anything = answer_text = True
                return {"content": sep + text}
            said_anything = answer_text = True
            return {"content": text.strip() + "\n\n"}

        # Hermes' stream is read by its own task so a handed-back turn can keep reading it.
        events: asyncio.Queue[Any] = asyncio.Queue()
        done = object()

        async def pump() -> None:
            try:
                async for item in self.entry.runtime_data.client.async_chat_stream(**request):
                    events.put_nowait(item)
            except HermesError as err:
                events.put_nowait(err)
            finally:
                events.put_nowait(done)

        self.hass.async_create_background_task(pump(), f"hermes_voice turn {session_id}")
        late_after = self._late_reply_after()
        deadline = asyncio.get_running_loop().time() + late_after if late_after else None
        handed_back = False
        try:
            while True:
                try:
                    async with asyncio.timeout_at(deadline):
                        event = await events.get()
                except TimeoutError:
                    handed_back = True
                    break
                if event is done:
                    break
                if isinstance(event, HermesError):
                    raise event
                if isinstance(event, ToolEvent):
                    screen.tool(event)
                if isinstance(event, TextDelta):
                    screen.delta(event.text)
                    if piece := chunker.feed(event.text):
                        for d in assistant():
                            yield d
                        yield say(piece)
                elif isinstance(event, ToolEvent) and event.running:
                    for d in assistant():
                        yield d
                    if piece := chunker.flush():
                        yield say(piece)
                    if not said_anything and working_phrase:
                        yield say(working_phrase)
                    open_tools[event.tool_call_id] = event.tool
                    yield {
                        "tool_calls": [
                            llm.ToolInput(
                                id=event.tool_call_id,
                                tool_name=event.tool,
                                tool_args={"label": event.label},
                                external=True,
                            )
                        ]
                    }
                elif isinstance(event, ToolEvent) and event.tool_call_id in open_tools:
                    open_tools.pop(event.tool_call_id, None)
                    role = "tool_result"
                    yield {
                        "role": "tool_result",
                        "tool_call_id": event.tool_call_id,
                        "tool_name": event.tool,
                        "result": llm.ToolResult(data={"status": "completed"}),
                    }
            if handed_back:
                for call_id, name in open_tools.items():  # keep the chat log well formed
                    yield {
                        "role": "tool_result",
                        "tool_call_id": call_id,
                        "tool_name": name,
                        "result": llm.ToolResult(data={"status": "continuing in the background"}),
                    }
                    role = "tool_result"
                for d in assistant():
                    yield d
                yield say(self._opt(CONF_LATE_REPLY_PHRASE) or DEFAULT_LATE_REPLY_PHRASE)
                # The chunker keeps any half-said sentence, so only the unheard rest is announced.
                self.hass.async_create_background_task(
                    self._finish_late(events, done, chunker, device_id, session_id, screen),
                    f"hermes_voice late reply {session_id}",
                )
            elif piece := chunker.flush():
                for d in assistant():
                    yield d
                yield say(piece)
        except HermesError as err:
            self._log_failure(err, session_id)
            screen.error(err)
            for d in assistant():
                yield d
            yield say(self._opt(CONF_FALLBACK_MESSAGE))
        if not answer_text:
            # The turn must end with something to say (e.g. Hermes stopped right after a tool).
            for d in assistant():
                yield d
            yield say(self._opt(CONF_FALLBACK_MESSAGE))

    async def _finish_late(
        self,
        events: asyncio.Queue[Any],
        done: object,
        chunker: VoiceChunker,
        device_id: str | None,
        session_id: str,
        screen: _Screen,
    ) -> None:
        """Read the rest of a handed-back turn and announce its answer on the satellite it came from."""
        parts: list[str] = []
        failed = False
        try:
            async with asyncio.timeout(LATE_REPLY_MAX_SECONDS):
                while (event := await events.get()) is not done:
                    if isinstance(event, HermesError):
                        self._log_failure(event, session_id)
                        failed = True
                    elif isinstance(event, TextDelta):
                        screen.delta(event.text)
                        if piece := chunker.feed(event.text):
                            parts.append(piece)
        except TimeoutError:
            LOGGER.warning("Late reply gave up after %ss (session %s)", LATE_REPLY_MAX_SECONDS, session_id)
            failed = True
        if piece := chunker.flush():
            parts.append(piece)
        text = " ".join(p.strip() for p in parts if p.strip())
        await self._announce(device_id, self._opt(CONF_FALLBACK_MESSAGE) if failed or not text else text)

    async def _announce(self, device_id: str | None, text: str) -> None:
        """Speak text on the assist satellite of the device a turn came from."""
        registry = er.async_get(self.hass)
        satellite = (
            next(
                (
                    e.entity_id
                    for e in er.async_entries_for_device(registry, device_id)
                    if e.domain == "assist_satellite"
                ),
                None,
            )
            if device_id
            else None
        )
        if satellite is None:
            LOGGER.warning("No assist satellite on device %s to announce a late reply: %s", device_id, text)
            return
        try:
            await self.hass.services.async_call(
                "assist_satellite",
                "announce",
                {"entity_id": satellite, "message": text, "preannounce": False},
                blocking=True,
            )
        except HomeAssistantError as err:
            LOGGER.warning("Could not announce a late reply on %s: %s", satellite, err)


class _Screen:
    """One turn's events for Hermes screens (screen.py). Does nothing when no hub is set up."""

    def __init__(self, hub: ScreenHub | None, device_id: str | None) -> None:
        self.hub = hub
        self.device_id = device_id
        self.text = ""  # the reply as Hermes wrote it, before voice cleanup: the screen shows it all

    def start(self, heard: str) -> None:
        if self.hub:
            self.hub.turn_start(self.device_id, heard)

    def delta(self, text: str) -> None:
        self.text += text
        if self.hub and text:
            self.hub.delta(self.device_id, text)

    def tool(self, event: ToolEvent) -> None:
        if self.hub:
            self.hub.tool(self.device_id, event.tool_call_id, event.tool, event.label, event.running)

    def error(self, err: HermesError) -> None:
        if self.hub:
            self.hub.error(self.device_id, type(err).__name__)

    def done(self) -> None:
        if self.hub:
            self.hub.reply_done(self.device_id, self.text)
