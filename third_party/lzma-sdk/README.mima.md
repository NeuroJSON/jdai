# LZMA SDK 26.00 (subset) in mima

- Source: https://www.7-zip.org/a/lzma2600.7z (sha256
  6b7d0c8ed1a67112d5337e4532ecdcb9fd2eab8b1f6bb54199f9b6a627b506cc), directory `C/`.
- Author: Igor Pavlov. License: public domain ("LZMA SDK is placed in the public domain";
  each file carries "Public domain").
- The files here are unmodified copies (verified byte for byte against the archive on
  2026-11-15): LZMA, LZMA2 and xz encoders/decoders with their multi-threading, match
  finders, CRC-32/CRC-64, SHA-256, branch filters and buffer helpers.
- Used by mimagen's lzma/lzip/xz codecs (`src/mima_lzma.cpp`); the `.lzma` and `.lzip`
  container code there is mima's own.
