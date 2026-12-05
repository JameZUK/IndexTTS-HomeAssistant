# IndexTTS for Home Assistant

**Real voices, with real feeling, for your home.**

Clone a voice from ten seconds of audio, tell it how to feel, and let Home Assistant speak with
it. A warm, unhurried narrator reads the morning briefing. A butler announces visitors at the
door. A shimmering synthetic voice speaks for the house itself. It all renders on your own GPU,
and nothing goes to the cloud.

Under the hood is [IndexTTS-2](https://github.com/index-tts/index-tts), an open text-to-speech
model with unusually fine control over emotion. This project puts it behind an API Home
Assistant already knows how to use, and adds what you need to live with it every day.

## Hear it

[![Play the demo: a smart home's very emotional morning, in one voice and nine moods](docs/demo/emotions-demo.png)](docs/demo/emotions-demo.mp4)

**[▶ Watch the video](docs/demo/emotions-demo.mp4)** or **[listen to the MP3](docs/demo/emotions-demo.mp3)**:
a smart home having a very emotional morning. One voice, nine moods, one render, with the moods
written into the text.

<details>
<summary>The text it was given</summary>

```
[tts: emotion=calm alpha=0.8]
Good morning. It's seven o'clock. The coffee is ready, the heating is on, and everything in the house is exactly where it should be.

[tts: emotion=happy alpha=0.8]
Oh! The washing machine has finished! Honestly, this is the best part of my day.

[tts: emotion=surprised alpha=0.8]
Wait. Somebody has opened the biscuit tin. At six in the morning? Who does that?

[tts: emotion=angry alpha=0.8]
And the fridge door has been open for forty minutes. Forty! I can hear the cheese getting warm.

[tts: emotion=sad alpha=0.8]
The cat walked past the camera eleven times today. Not once did she look at me.

[tts: emotion=afraid alpha=0.8]
There's a noise in the garage. It's probably the boiler. Please let it be the boiler.

[tts: emotion=disgusted alpha=0.8]
Someone has added pineapple pizza to the shopping list. Again.

[tts: emotion=melancholic alpha=0.8]
Sometimes I wonder what the robot vacuum dreams about. Probably the same corner of the kitchen. Forever.

[tts: emotion=calm alpha=0.8]
Anyway. Have a lovely day. I'll be right here, watching the thermostat.
```

</details>

<sub>Rendered by this server on IndexTTS-2 (an RTX 2000 Ada took 103 s for the 62 s of speech), as a
single clip, unedited apart from a level change. The voice is derived from the EARS dataset
(speaker p008, CC BY-NC 4.0) and pitch-shifted so it isn't a copy of him; the demo files are
CC BY-NC 4.0 too.</sub>

## What you can do

- **Clone a voice from about 10 seconds of audio.** There's no training: upload a clip and the
  voice exists, with its accent, timbre and way of speaking. A built-in check tells you whether
  a clip will clone well before you commit to it.
- **Give it feelings.** Happy, sad, angry, afraid, surprised, calm and more, blended and at any
  strength. Or let it read the mood from the words themselves.
- **Change the mood mid-message.** A briefing can be calm about the bins and delighted about the
  weekend. The controls are written into the text, so they work from any automation.
- **Create characters.** Borrow the delivery of a single line ("say it like *that*"), splice
  short lines into one voice, shift a recording's pitch to make someone new, or add a shimmer for
  an AI voice.
- **Speak instantly.** Repeated announcements come from a cache in milliseconds. Long reports
  render in the background and play the moment they're due.
- **Sound like one take.** Long text is cut at sentences and paragraphs and joined with the
  voice's own room tone: no mid-sentence restarts, no dead air. It streams as it renders.
- **Keep every voice at the same volume,** without flattening how each one speaks.
- **Audition everything in the browser.** A built-in console measures clips, tries voices and
  moods, and pre-renders phrases.

![The browser console: a library of voices, each with a quality verdict, and the selected voice's waveform and measurements](docs/images/console.png)

<sub>The built-in console. The voices shown are demo voices made from synthetic audio.</sub>

## What it looks like from Home Assistant

Pick a voice, write the message, and put the mood in square brackets:

```yaml
action: tts.speak
target:
  entity_id: tts.indextts
data:
  media_player_entity_id: media_player.kitchen
  options:
    voice: narrator
  message: |-
    [tts: emotion=calm]
    Good morning. It's four degrees outside, and the bins go out tonight.

    [tts: emotion=happy]
    And tomorrow is Saturday, so no alarm!
```

## How it fits together

```
Home Assistant ─► wyoming_openai ─► this server ─► IndexTTS-2 on your GPU
      │          (Wyoming bridge)        ▲
      └── play a URL, or a clip ─────────┘
```

Home Assistant talks to TTS engines over Wyoming.
[`wyoming_openai`](https://github.com/roryeckel/wyoming_openai) turns that into the OpenAI speech
API, which this server speaks. For long text, HA can also play audio straight from the server
as it streams, or a clip rendered earlier.

## Get started

You'll need:

- Linux with an NVIDIA GPU and about 8 GB of free VRAM;
- [IndexTTS](https://github.com/index-tts/index-tts) installed in `~/index-tts`, with the
  IndexTTS-2 weights;
- Docker, for the Home Assistant bridge.

```sh
# 1. Install the server (a systemd service on port 8021)
git clone https://github.com/JameZUK/IndexTTS-HomeAssistant.git
cd IndexTTS-HomeAssistant
sudo ./deploy/install.sh

# 2. Make a voice: check the recording, then store it
curl -s -X POST http://localhost:8021/v1/voices/analyze -F voice_file=@me.wav | jq .verdict
curl -X POST http://localhost:8021/v1/voices -F voice_file=@me.wav -F voice_name=narrator

# 3. Hear it
curl -X POST http://localhost:8021/v1/audio/speech -H 'Content-Type: application/json' \
     -d '{"input": "[tts: emotion=happy] The washing machine has finished!", "voice": "narrator"}' \
     --output hello.wav
```

Then open **<http://localhost:8021/>** to try voices and moods in the console. To connect Home
Assistant, follow **[docs/home-assistant.md](docs/home-assistant.md)**: one container and one
integration.

## Documentation

| | |
|---|---|
| [Home Assistant](docs/home-assistant.md) | Connecting HA, sending moods from automations, pre-rendered reports, and what a real household learned |
| [Making voices](docs/voices.md) | What makes a good clip, default moods, borrowed deliveries, effects, levels |
| [Reference clips](docs/references.md) | Finding, cutting and shaping recordings, and consent |
| [API reference](docs/api.md) | Every request field, text directive and endpoint; the lexicon, cache and clips |
| [Install and configure](docs/configuration.md) | The installer, every setting, logs, benchmarking, development |
| [Long text](docs/long-text.md) | How long text is cut, joined and streamed |
| [Performance](docs/performance.md) | Measured timings, why IndexTTS-2 and not 2.5, reliability |
| Design notes | [Clip slots](docs/clip-slots.md) and [voice levels](docs/voice-levels.md) |

## Good to know

- **A fresh line takes a few seconds:** about 4–5 s for a short sentence on an RTX 2000 Ada.
  That's what the cache and the pre-rendered clips are for. Keep a fast engine such as Kokoro
  alongside for alerts that must be instant.
- **It runs IndexTTS-2 on purpose.** 2.5 is faster but turned British voices American. It's
  one setting away; the [details](docs/performance.md#why-not-indextts-25) are worth reading
  first.
- **There's no authentication.** Keep it on your LAN.
- **It's used in a real house.** Built for one household's daily announcements, and running
  there since November 2026.

## Voices, consent and licence

Cloning a voice reproduces a real person, and the results are convincing. Use only recordings
you have the right to use (your own voice, people who agree, licensed datasets), keep what you
make private unless they agreed otherwise, and never use it to impersonate anyone. This
repository contains no voices, and its only audio is the demo above, made with a voice from a
dataset licensed for it. [docs/references.md](docs/references.md) covers sourcing recordings
responsibly.

The code is MIT ([LICENSE](LICENSE)). The demo files in `docs/demo/` are CC BY-NC 4.0, as
derivatives of EARS. **The model is not:** IndexTTS-2 ships under the bilibili
Model Use License Agreement, which is royalty-free but requires a separate licence above 100 M
monthly active users or ¥1 bn annual revenue. Read the licence that comes with the weights.

## Acknowledgements

- [IndexTTS](https://github.com/index-tts/index-tts), by bilibili's Index team, does the hard part.
- [wyoming_openai](https://github.com/roryeckel/wyoming_openai) bridges Wyoming and the OpenAI
  API.
- EARS (Richter et al., Interspeech 2024) is a consented, CC BY-NC 4.0 speech dataset.
