# jdi examples

## C++: `neurojson::jdata`

Small programs written with jdi's nlohmann/json-style interface. CMake builds them with the
library (`JDI_BUILD_EXAMPLES`, on by default), and `ctest` runs them with the tests.

| example | shows |
|---|---|
| [`cpp/hello_jdata.cpp`](cpp/hello_jdata.cpp) | a document built from initializer lists; members, items and conversions; JSON text, BJData bytes and the round trip; JSON-Mmap paths and JSON Pointers; errors |
| [`cpp/arrays.cpp`](cpp/arrays.cpp) | typed N-D arrays: matrices from nested braces (`matrix`), a volume of zeros (`zeros`) filled through a view (`nd<float>()`), `std::vector` in and out; saving with zstd, byte shuffling and N-D tiles; reading back the whole file or only some members |
| [`cpp/user_types.cpp`](cpp/user_types.cpp) | your own types: `JDI_DEFINE_TYPE`, or `to_jdata`/`from_jdata` by hand; a list of structs as records (a structure-of-arrays in BJData); standard containers |

To build one by hand against an installed jdi:

```sh
c++ -std=c++11 -I/path/to/jdi/include hello_jdata.cpp /path/to/libjdi.a -lpthread -o hello_jdata
```
