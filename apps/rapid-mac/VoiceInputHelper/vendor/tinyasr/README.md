# tinyasr

**tinyasr** is a lightweight speech recognition library and collection of quantized INT4 models bringing competitive, multilingual ASR accuracy at a tiny download size (~30–38 MiB per model) for 75 languages to every device — mobile, desktop, and browser (WebAssembly).

**Live Web Demo**: https://dkaraush.github.io/tinyasr/web/

**HuggingFace**: https://huggingface.co/TelegramMessenger/TinyASR

**Full Benchmark**: https://dkaraush.github.io/tinyasr/benchmark.html

<img src="benchmark.svg" width="1160">

### Features

- **Tiny download & memory footprint**: ~30–38 MiB gzipped models (~40–46 MB loaded in RAM, INT4 weights kept quantized in memory, streaming `.tzf` load and chunked sliding-window file transcription) covering 75 languages and script variants.
- **Fast on-device inference**: ~48× realtime on Samsung Galaxy Z Fold7, ~155× realtime on Apple Silicon (M5 Pro, 4 threads), ~65× realtime on single-threaded WebAssembly (M5 Pro, relaxed SIMD; ~90×+ with 4 threads in Chrome) in full-context second-pass mode (`beam=4`).
- **Streaming + second pass**: live streaming with real-time updates for the open sentence, plus a higher-accuracy chunked full-context pass over finished recordings with constant ~2–3 MiB audio RAM.
- **Ready-to-use output**: punctuation, capitalization, word timestamps, automatic paragraph splitting for long text (>300 chars via 700 KB `tinypar`), built-in Silero VAD, and end-of-turn detection.
- **Spoken language identification**: `tinylid` (78 languages, 4-bit Whisper-tiny encoder, ~4 MiB) is part of the library, with its own C API (`include/tinylid.h`), and hears only the speech Silero VAD finds (`tinylid_set_vad`, `tinylid_speech`): music, noise and silence are left out.
- **Portable & zero dependencies**: multi-threaded Rust library with SIMD kernels for ARM (`i8mm`, `dotprod`, NEON), x86_64 (AVX-512 VNNI, AVX-VNNI, AVX2, AVX), and WebAssembly (SIMD128, Relaxed SIMD).

### Building (Native)

```bash
cargo build --release --features c-api
# library will be built at target/release/libtinyasr.a
# include headers are at include/tinyasr.h and include/tinylid.h (language identification)
```

### Models

**Full Benchmark**: https://dkaraush.github.io/tinyasr/benchmark.html

<table>
  <thead>
    <tr>
      <th rowspan="2">Size</th>
      <th rowspan="2">Language</th>
      <th colspan="4">FLEURS (WER / CER)</th>
      <th colspan="4">Common Voice 17 (WER / CER)</th>
    </tr>
    <tr>
      <th>tinyasr</th>
      <th>MLKit</th>
      <th>Apple Speech</th>
      <th>Apple Dict</th>
      <th>tinyasr</th>
      <th>MLKit</th>
      <th>Apple Speech</th>
      <th>Apple Dict</th>
    </tr>
  </thead>
  <tbody>
    <tr><td rowspan="3" align="right">31.9 MiB</td><td>English</td><td align="right">7.8 / 3.4</td><td align="right">11.6 / 5.6</td><td align="right"><b>7.4 / 3.2</b></td><td align="right">12.1 / 5.6</td><td align="right">13.5 / 6.6</td><td align="right">22.3 / 12.9</td><td align="right"><b>11.7 / 5.8</b></td><td align="right">20.4 / 11.7</td></tr>
    <tr><td>Russian</td><td align="right"><b>5.1 / 1.4</b></td><td align="right">11.6 / 3.4</td><td align="right">—</td><td align="right">10.8 / 3.0</td><td align="right"><b>7.6 / 2.1</b></td><td align="right">15.3 / 5.4</td><td align="right">—</td><td align="right">14.2 / 4.5</td></tr>
    <tr><td>Ukrainian</td><td align="right"><b>6.5 / 1.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">12.9 / 6.0</td><td align="right"><b>8.6 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">15.2 / 7.1</td></tr>
    <tr><td rowspan="2" align="right">35.5 MiB</td><td>Chinese (Simplified)</td><td align="right">10.0</td><td align="right">20.2</td><td align="right"><b>9.2</b></td><td align="right">11.7</td><td align="right">13.1</td><td align="right">26.0</td><td align="right"><b>12.2</b></td><td align="right">17.1</td></tr>
    <tr><td>Chinese (Traditional)</td><td align="right"><b>9.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">30.4 MiB</td><td>Hindi</td><td align="right"><b>10.4 / 3.9</b></td><td align="right">26.5 / 10.3</td><td align="right">26.1 / 10.0</td><td align="right">30.9 / 16.9</td><td align="right"><b>10.8 / 4.1</b></td><td align="right">28.2 / 11.7</td><td align="right">29.6 / 10.3</td><td align="right">32.7 / 16.3</td></tr>
    <tr><td>Urdu</td><td align="right"><b>13.1 / 4.6</b></td><td align="right">—</td><td align="right">92.1 / 37.7</td><td align="right">—</td><td align="right"><b>13.3 / 4.9</b></td><td align="right">—</td><td align="right">92.3 / 38.0</td><td align="right">—</td></tr>
    <tr><td>Marathi</td><td align="right"><b>18.2 / 5.5</b></td><td align="right">—</td><td align="right">38.1 / 11.3</td><td align="right">—</td><td align="right"><b>18.1 / 4.0</b></td><td align="right">—</td><td align="right">34.0 / 7.8</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">30.7 MiB</td><td>Spanish</td><td align="right">5.7 / 2.0</td><td align="right">7.4 / 2.9</td><td align="right"><b>4.9 / 1.9</b></td><td align="right">7.6 / 2.7</td><td align="right">8.9 / 3.3</td><td align="right">11.2 / 5.4</td><td align="right"><b>6.4 / 2.1</b></td><td align="right">11.7 / 5.1</td></tr>
    <tr><td>Portuguese</td><td align="right">6.5 / 2.2</td><td align="right">9.4 / 3.7</td><td align="right"><b>4.8 / 1.9</b></td><td align="right">8.0 / 3.2</td><td align="right">9.1 / 3.5</td><td align="right">11.8 / 5.5</td><td align="right"><b>5.7 / 2.0</b></td><td align="right">11.1 / 5.0</td></tr>
    <tr><td>Italian</td><td align="right">4.9 / 1.3</td><td align="right">7.3 / 2.3</td><td align="right"><b>4.2 / 1.4</b></td><td align="right">6.1 / 1.8</td><td align="right">7.5 / 2.3</td><td align="right">10.7 / 4.1</td><td align="right"><b>5.4 / 1.6</b></td><td align="right">9.6 / 3.2</td></tr>
    <tr><td align="right">29.8 MiB</td><td>Arabic</td><td align="right"><b>5.0 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">19.1 / 6.9</td><td align="right"><b>6.2 / 1.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">24.6 / 9.3</td></tr>
    <tr><td rowspan="2" align="right">30.8 MiB</td><td>French</td><td align="right">8.8 / 3.0</td><td align="right">19.2 / 8.7</td><td align="right"><b>7.1 / 2.5</b></td><td align="right">16.3 / 6.4</td><td align="right">13.6 / 5.0</td><td align="right">24.4 / 12.1</td><td align="right"><b>10.8 / 4.2</b></td><td align="right">20.4 / 9.6</td></tr>
    <tr><td>German</td><td align="right">7.7 / 2.1</td><td align="right">13.6 / 4.5</td><td align="right"><b>6.8 / 2.2</b></td><td align="right">13.7 / 4.1</td><td align="right">9.4 / 2.9</td><td align="right">15.9 / 6.7</td><td align="right"><b>7.5 / 2.2</b></td><td align="right">16.2 / 6.1</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Bengali</td><td align="right"><b>14.4 / 4.6</b></td><td align="right">—</td><td align="right">71.4 / 19.8</td><td align="right">—</td><td align="right"><b>9.9 / 2.6</b></td><td align="right">—</td><td align="right">69.3 / 19.1</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">29.9 MiB</td><td>Indonesian</td><td align="right"><b>5.9 / 1.9</b></td><td align="right">10.2 / 4.4</td><td align="right">—</td><td align="right">7.5 / 4.0</td><td align="right"><b>6.3 / 2.3</b></td><td align="right">9.9 / 4.9</td><td align="right">—</td><td align="right">8.2 / 4.0</td></tr>
    <tr><td>Malay</td><td align="right"><b>8.5 / 2.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">13.7 / 5.4</td><td align="right"><b>4.9 / 1.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">5.2 / 1.6</td></tr>
    <tr><td rowspan="3" align="right">37.0 MiB</td><td>Japanese (Kanji + Kana)</td><td align="right">7.7</td><td align="right">11.9</td><td align="right"><b>6.2</b></td><td align="right">9.5</td><td align="right">15.1</td><td align="right">19.8</td><td align="right"><b>14.6</b></td><td align="right">18.4</td></tr>
    <tr><td>Japanese (Hiragana)</td><td align="right"><b>5.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>16.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Japanese (Katakana)</td><td align="right"><b>5.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>16.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="4" align="right">37.0 MiB</td><td>Telugu</td><td align="right"><b>21.2 / 5.9</b></td><td align="right">—</td><td align="right">61.1 / 15.3</td><td align="right">—</td><td align="right"><b>36.3 / 7.7</b></td><td align="right">—</td><td align="right">65.9 / 13.7</td><td align="right">—</td></tr>
    <tr><td>Tamil</td><td align="right"><b>25.0 / 8.2</b></td><td align="right">—</td><td align="right">85.9 / 28.6</td><td align="right">—</td><td align="right"><b>28.6 / 4.8</b></td><td align="right">—</td><td align="right">83.6 / 23.1</td><td align="right">—</td></tr>
    <tr><td>Kannada</td><td align="right"><b>19.0 / 6.1</b></td><td align="right">—</td><td align="right">37.7 / 9.2</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Malayalam</td><td align="right"><b>18.7 / 5.7</b></td><td align="right">—</td><td align="right">83.0 / 20.6</td><td align="right">—</td><td align="right"><b>33.6 / 7.1</b></td><td align="right">—</td><td align="right">89.3 / 20.1</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">29.9 MiB</td><td>Turkish</td><td align="right"><b>7.5 / 2.1</b></td><td align="right">10.8 / 3.1</td><td align="right">—</td><td align="right">12.7 / 3.3</td><td align="right"><b>7.9 / 2.0</b></td><td align="right">11.7 / 3.4</td><td align="right">—</td><td align="right">14.6 / 4.8</td></tr>
    <tr><td>Azerbaijani</td><td align="right"><b>10.6 / 3.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>10.7 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">37.9 MiB</td><td>Cantonese</td><td align="right">11.1</td><td align="right">—</td><td align="right"><b>8.8</b></td><td align="right">10.1</td><td align="right"><b>6.8</b></td><td align="right">—</td><td align="right">9.5</td><td align="right">9.7</td></tr>
    <tr><td align="right">35.1 MiB</td><td>Vietnamese</td><td align="right"><b>6.8 / 4.0</b></td><td align="right">9.9 / 6.2</td><td align="right">—</td><td align="right">10.8 / 6.3</td><td align="right"><b>6.2 / 2.9</b></td><td align="right">13.2 / 7.7</td><td align="right">—</td><td align="right">7.7 / 4.5</td></tr>
    <tr><td align="right">36.0 MiB</td><td>Korean</td><td align="right">5.5</td><td align="right">8.2</td><td align="right"><b>5.3</b></td><td align="right">8.5</td><td align="right"><b>5.1</b></td><td align="right">11.9</td><td align="right">6.4</td><td align="right">15.9</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Persian</td><td align="right"><b>5.5 / 1.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>11.7 / 3.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="5" align="right">36.5 MiB</td><td>Punjabi</td><td align="right"><b>16.6 / 6.9</b></td><td align="right">—</td><td align="right">61.6 / 20.1</td><td align="right">—</td><td align="right"><b>17.0 / 5.8</b></td><td align="right">—</td><td align="right">55.7 / 16.7</td><td align="right">—</td></tr>
    <tr><td>Sinhala</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Gujarati</td><td align="right"><b>17.6 / 5.0</b></td><td align="right">—</td><td align="right">44.7 / 12.7</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Odia</td><td align="right"><b>19.7 / 4.7</b></td><td align="right">—</td><td align="right">50.6 / 14.6</td><td align="right">—</td><td align="right"><b>24.4 / 4.5</b></td><td align="right">—</td><td align="right">48.5 / 10.9</td><td align="right">—</td></tr>
    <tr><td>Assamese</td><td align="right"><b>19.5 / 5.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>16.5 / 4.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Thai</td><td align="right">8.7</td><td align="right">8.9</td><td align="right">—</td><td align="right"><b>8.3</b></td><td align="right">4.7</td><td align="right">4.8</td><td align="right">—</td><td align="right"><b>3.8</b></td></tr>
    <tr><td>Lao</td><td align="right"><b>15.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.0 MiB</td><td>Amharic</td><td align="right"><b>17.8 / 5.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>26.8 / 10.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Burmese</td><td align="right"><b>6.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">30.3 MiB</td><td>Polish</td><td align="right"><b>7.0 / 2.2</b></td><td align="right">11.9 / 4.6</td><td align="right">—</td><td align="right">12.8 / 6.5</td><td align="right"><b>6.0 / 1.6</b></td><td align="right">10.6 / 4.0</td><td align="right">—</td><td align="right">11.5 / 5.3</td></tr>
    <tr><td>Czech</td><td align="right"><b>7.5 / 2.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">15.0 / 7.2</td><td align="right"><b>5.3 / 1.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">11.6 / 6.0</td></tr>
    <tr><td>Slovak</td><td align="right"><b>5.6 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">11.9 / 5.9</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="3" align="right">32.6 MiB</td><td><a href="#uzbek-kotib">Uzbek (Latin)</a></td><td align="right"><b>10.1 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.6 / 1.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Uzbek (Mixed)</td><td align="right"><b>9.7</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Uzbek (Cyrillic)</td><td align="right"><b>10.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Romanian</td><td align="right"><b>10.9 / 3.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">17.8 / 12.0</td><td align="right"><b>9.7 / 2.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">11.5 / 4.4</td></tr>
    <tr><td>Albanian</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>12.8 / 3.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="7" align="right">36.5 MiB</td><td>Dutch</td><td align="right"><b>11.3 / 3.6</b></td><td align="right">14.6 / 6.2</td><td align="right">—</td><td align="right">16.9 / 6.6</td><td align="right">7.2 / 2.6</td><td align="right"><b>6.9 / 2.9</b></td><td align="right">—</td><td align="right">8.8 / 3.5</td></tr>
    <tr><td>Afrikaans</td><td align="right"><b>18.8 / 8.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>14.5 / 4.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Swedish</td><td align="right"><b>14.5 / 4.5</b></td><td align="right">18.5 / 6.5</td><td align="right">—</td><td align="right">17.7 / 6.1</td><td align="right"><b>12.4 / 5.1</b></td><td align="right">16.9 / 7.9</td><td align="right">—</td><td align="right">13.8 / 6.0</td></tr>
    <tr><td>Danish</td><td align="right"><b>16.8 / 8.2</b></td><td align="right">24.9 / 10.1</td><td align="right">—</td><td align="right">17.7 / 7.2</td><td align="right"><b>10.9 / 3.9</b></td><td align="right">20.4 / 9.2</td><td align="right">—</td><td align="right">13.9 / 5.0</td></tr>
    <tr><td>Norwegian (Bokmål)</td><td align="right">9.5 / 4.2</td><td align="right"><b>8.9 / 2.9</b></td><td align="right">—</td><td align="right">13.3 / 4.8</td><td align="right">20.4 / 10.3</td><td align="right"><b>18.2 / 9.9</b></td><td align="right">—</td><td align="right">26.6 / 15.4</td></tr>
    <tr><td>Norwegian (Nynorsk)</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>27.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Icelandic</td><td align="right"><b>10.8 / 4.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>13.6 / 3.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">28.7 MiB</td><td>Khmer</td><td align="right"><b>8.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">36.0 MiB</td><td>Kazakh</td><td align="right"><b>7.9 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>19.7 / 10.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Kyrgyz</td><td align="right"><b>10.4 / 4.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>12.6 / 8.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Kurdish (Kurmanji)</td><td align="right"><b>34.8 / 14.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>11.5 / 2.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Kurdish (Sorani)</td><td align="right"><b>27.8 / 7.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>26.7 / 7.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">34.2 MiB</td><td>Greek</td><td align="right"><b>10.6 / 5.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">14.0 / 8.0</td><td align="right"><b>9.2 / 2.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">13.6 / 6.4</td></tr>
    <tr><td rowspan="3" align="right">36.0 MiB</td><td>Hungarian</td><td align="right"><b>13.6 / 3.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">21.8 / 13.0</td><td align="right"><b>11.4 / 2.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">15.2 / 7.0</td></tr>
    <tr><td>Finnish</td><td align="right"><b>9.1 / 2.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>9.3 / 1.7</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Estonian</td><td align="right"><b>9.7 / 2.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>15.9 / 3.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="7" align="right">35.1 MiB</td><td>Serbian (Cyrillic)</td><td align="right"><b>6.4 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.3 / 2.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Serbian (Latin)</td><td align="right"><b>6.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Bulgarian</td><td align="right"><b>9.2 / 2.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>9.7 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Croatian</td><td align="right"><b>8.7 / 2.8</b></td><td align="right">—</td><td align="right">—</td><td align="right">21.5 / 11.2</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Slovenian</td><td align="right"><b>10.3 / 3.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.5 / 2.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Bosnian</td><td align="right"><b>8.2 / 2.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Macedonian</td><td align="right"><b>6.0 / 2.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.1 / 1.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.0 MiB</td><td>Tajik</td><td align="right"><b>11.8 / 5.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>7.1 / 3.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">36.0 MiB</td><td>Hebrew</td><td align="right"><b>20.3 / 9.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">35.0 / 15.5</td><td align="right"><b>16.9 / 5.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">35.8 / 20.1</td></tr>
    <tr><td align="right">35.1 MiB</td><td>Turkmen</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>14.9 / 3.4</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Armenian</td><td align="right"><b>13.5 / 3.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>13.7 / 3.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Georgian</td><td align="right"><b>13.2 / 3.3</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>8.6 / 1.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">36.0 MiB</td><td>Tatar</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.5 / 3.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Bashkir</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.3 / 2.2</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.0 MiB</td><td>Mongolian</td><td align="right"><b>11.9 / 4.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td align="right">35.1 MiB</td><td>Belarusian</td><td align="right"><b>10.6 / 4.1</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>5.7 / 1.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td rowspan="2" align="right">35.1 MiB</td><td>Lithuanian</td><td align="right"><b>12.1 / 5.6</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>7.6 / 1.5</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
    <tr><td>Latvian</td><td align="right"><b>6.8 / 1.9</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right"><b>6.2 / 2.0</b></td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
  </tbody>
</table>

### License

tinyasr, including the model files in `models/`, is licensed under the [GNU General Public License v3.0 or later](LICENSE). If you distribute the app with this library or models, either for non-commercial or commercial use, please contribute to open source and release source code of your app.

Models were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), a corpus of Creative Commons-licensed YouTube audio; see the dataset card for per-source attribution. Voice activity detection uses [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).

### Attribution

<a id="uzbek-kotib"></a>
- The Uzbek model was trained in collaboration with [kotib.ai](https://kotib.ai/), which contributed to dataset collection and benchmarking.
