"""Late replies: a slow turn is handed back, and its answer is announced on the satellite later."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_mock_service
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

from custom_components.hermes_voice.client import HermesError, TextDelta, ToolEvent
from custom_components.hermes_voice.const import (
    CONF_LATE_REPLY_AFTER,
    DEFAULT_FALLBACK_MESSAGE,
    DEFAULT_LATE_REPLY_PHRASE,
)

from .conftest import BASE, MODELS, make_entry

AGENT = "conversation.voice_spike"


async def _setup(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, events: list[Any]):
    """Set up the entry with late replies after 0.1 s and a fake Hermes stream.

    events: TextDelta/ToolEvent to stream; a float sleeps that long; a HermesError is raised.
    """
    aioclient_mock.get(f"{BASE}/models", json=MODELS)
    entry = make_entry({CONF_LATE_REPLY_AFTER: 0.1})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    async def fake_stream(**request: Any) -> AsyncIterator[Any]:
        for item in events:
            if isinstance(item, float):
                await asyncio.sleep(item)
            elif isinstance(item, HermesError):
                raise item
            else:
                yield item

    entry.runtime_data.client.async_chat_stream = fake_stream
    return entry


def _satellite_device(hass: HomeAssistant) -> str:
    """A device with an assist satellite entity; returns the device id."""
    owner = MockConfigEntry(domain="esphome")
    owner.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=owner.entry_id, identifiers={("esphome", "show")}
    )
    er.async_get(hass).async_get_or_create(
        "assist_satellite",
        "esphome",
        "show-sat",
        device_id=device.id,
        config_entry=owner,
        suggested_object_id="echo_show",
    )
    return device.id


async def _say(hass: HomeAssistant, device_id: str | None) -> str:
    result = await conversation.async_converse(
        hass, "what should I watch", None, Context(user_id="u"), agent_id=AGENT, device_id=device_id
    )
    return " ".join(result.response.speech["plain"]["speech"].split())


async def _wait_for(calls: list[Any]) -> None:
    for _ in range(100):
        if calls:
            return
        await asyncio.sleep(0.02)


async def test_slow_turn_is_handed_back_and_announced(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """Past the deadline: the late phrase is said, and the rest is announced on the satellite."""
    await _setup(
        hass,
        aioclient_mock,
        [
            TextDelta("Let me check. "),
            ToolEvent("c1", "ask_profile", "media", running=True),
            0.4,
            ToolEvent("c1", "ask_profile", "media", running=False),
            TextDelta("Watch Breeder tonight."),
        ],
    )
    calls = async_mock_service(hass, "assist_satellite", "announce")
    device_id = _satellite_device(hass)
    speech = await _say(hass, device_id)
    assert DEFAULT_LATE_REPLY_PHRASE in speech
    assert not calls  # nothing announced before the answer lands
    await _wait_for(calls)
    assert len(calls) == 1
    assert calls[0].data == {
        "entity_id": "assist_satellite.echo_show",
        "message": "Watch Breeder tonight.",
        "preannounce": False,
    }


async def test_fast_turn_is_unchanged(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """Under the deadline: answered in the turn, nothing announced."""
    await _setup(hass, aioclient_mock, [TextDelta("Seventy two and sunny.")])
    calls = async_mock_service(hass, "assist_satellite", "announce")
    speech = await _say(hass, _satellite_device(hass))
    assert speech == "Seventy two and sunny."
    await asyncio.sleep(0.2)
    assert not calls


async def test_failed_late_turn_announces_fallback(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """A handed-back turn that fails still gets an answer: the fallback message."""
    await _setup(hass, aioclient_mock, [0.3, HermesError("boom")])
    calls = async_mock_service(hass, "assist_satellite", "announce")
    speech = await _say(hass, _satellite_device(hass))
    assert speech == DEFAULT_LATE_REPLY_PHRASE
    await _wait_for(calls)
    assert calls[0].data["message"] == DEFAULT_FALLBACK_MESSAGE


async def test_no_satellite_announces_nothing(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """Without a device to speak on, the late answer is only logged."""
    await _setup(hass, aioclient_mock, [0.3, TextDelta("Done.")])
    calls = async_mock_service(hass, "assist_satellite", "announce")
    assert await _say(hass, None) == DEFAULT_LATE_REPLY_PHRASE
    await asyncio.sleep(0.5)
    assert not calls
