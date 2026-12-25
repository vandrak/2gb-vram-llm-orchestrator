#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

static uint8_t byte_at(const std::vector<uint32_t>& words, size_t byte_offset) {
    return static_cast<uint8_t>(words[byte_offset / 4] >> ((byte_offset % 4) * 8));
}

static uint16_t half_at(const std::vector<uint32_t>& words, size_t byte_offset) {
    assert((byte_offset & 1) == 0);
    return static_cast<uint16_t>(words[byte_offset / 4] >> ((byte_offset % 4) * 8));
}

int main() {
    // Deliberately use distinct bytes so block 1's half-word scale at byte 18
    // verifies the upper half of a uint word (two-byte alignment shift).
    std::vector<uint8_t> packed(36, 0);
    packed[0] = 0x00; packed[1] = 0x3c; // f16 1.0
    packed[2] = 0x21;
    packed[17] = 0xfe;
    packed[18] = 0x00; packed[19] = 0xc0; // f16 -2.0
    packed[20] = 0x43;
    packed[35] = 0xdc;

    std::vector<uint32_t> words((packed.size() + 3) / 4, 0);
    std::memcpy(words.data(), packed.data(), packed.size());
    assert(half_at(words, 0) == 0x3c00);
    assert(byte_at(words, 2) == 0x21);
    assert(byte_at(words, 17) == 0xfe);
    assert(half_at(words, 18) == 0xc000);
    assert(byte_at(words, 20) == 0x43);
    assert(byte_at(words, 35) == 0xdc);
}
