#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>
#include <termios.h>
#include <fcntl.h>
#include <sys/select.h>
#include <signal.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>

#define MEM_SIZE 65536
#define IVT_SYSCALL 0x0000
#define IVT_TIMER   0x0004
#define IVT_FAULT   0x0008

// MMIO Addresses
#define MMIO_UART_TX         0xF000
#define MMIO_UART_RX         0xF004
#define MMIO_UART_STATUS     0xF008
#define MMIO_TIMER_TICK      0xF00C
#define MMIO_SYS_HALT        0xF010
#define MMIO_ARENA_BUDGET    0xF014
#define MMIO_ARENA_EXEC_MIN  0xF018
#define MMIO_ARENA_EXEC_MAX  0xF01C
#define MMIO_ARENA_WRITE_MIN 0xF020
#define MMIO_ARENA_WRITE_MAX 0xF024
#define MMIO_ARENA_REM       0xF028
#define MMIO_ARENA_ALLOW_IO  0xF02C
#define MMIO_ARENA_ENTER     0xF030
#define MMIO_PEER_RX         0xF034
#define MMIO_PEER_STATUS     0xF038
#define MMIO_PEER_TX         0xF03C
#define MMIO_SEED            0xF040
#define MMIO_SNAP_SAVE       0xF044
#define MMIO_DUAL_CHANNEL    0xF048
#define MMIO_DUAL_ASSERT     0xF04C
#define MMIO_DUAL_FAULTS     0xF050

#define DUAL_CH_LEGACY  0u
#define DUAL_CH_INQUIRY 1u
#define DUAL_CH_LOCKED  2u

#define ARENA_STACK_MIN 0xE000
#define ARENA_STACK_MAX 0xE7FC

#define SNAP_MAGIC 0x53504553u
#define SNAP_VER   1u

// Flags
#define FLAG_Z  (1 << 0)
#define FLAG_N  (1 << 1)
#define FLAG_C  (1 << 2)
#define FLAG_IE (1 << 3)

// Opcodes
enum {
    OP_NOP     = 0x00,
    OP_HLT     = 0x01,
    OP_MOV     = 0x02,
    OP_LDI     = 0x03,
    OP_ADD     = 0x04,
    OP_ADDI    = 0x05,
    OP_SUB     = 0x06,
    OP_MUL     = 0x07,
    OP_AND     = 0x08,
    OP_OR      = 0x09,
    OP_XOR     = 0x0A,
    OP_SHL     = 0x0B,
    OP_SHR     = 0x0C,
    OP_CMP     = 0x0D,
    OP_CMPI    = 0x0E,
    OP_LD      = 0x10,
    OP_ST      = 0x11,
    OP_LDB     = 0x12,
    OP_STB     = 0x13,
    OP_PUSH    = 0x14,
    OP_POP     = 0x15,
    OP_JMP     = 0x16,
    OP_JEQ     = 0x17,
    OP_JNE     = 0x18,
    OP_JLT     = 0x19,
    OP_JGT     = 0x1A,
    OP_CALL    = 0x1B,
    OP_RET     = 0x1C,
    OP_SYSCALL = 0x1D,
    OP_IRET    = 0x1E,
    OP_STI     = 0x1F,
    OP_CLI     = 0x20,
};

static volatile sig_atomic_t timer_irq_pending = 0;

static void sigalrm_handler(int sig) {
    (void)sig;
    timer_irq_pending = 1;
}

typedef struct {
    uint32_t r[16];     // R0..R14 general, R15 = SP
    uint32_t pc;
    uint32_t flags;
    uint64_t ticks;
    bool running;
    bool faulted;
    uint32_t arena_budget;
    uint32_t arena_rem;
    uint32_t arena_exec_min;
    uint32_t arena_exec_max;
    uint32_t arena_write_min;
    uint32_t arena_write_max;
    uint32_t arena_allow_io;
    uint32_t saved_kernel_sp;
    int peer_in_fd;
    int peer_out_fd;
    int peer_udp_fd;
    struct sockaddr_in peer_udp_dst;
    bool has_udp_dst;
    uint32_t seed;
    uint32_t dual_channel;
    uint32_t dual_assert_ok;
    uint32_t dual_faults;
    const char *snap_dump_path;
    uint8_t mem[MEM_SIZE];
} VM;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t r[16];
    uint32_t pc;
    uint32_t flags;
    uint64_t ticks;
    uint32_t seed;
    uint32_t arena_budget;
    uint32_t arena_rem;
    uint32_t arena_exec_min;
    uint32_t arena_exec_max;
    uint32_t arena_write_min;
    uint32_t arena_write_max;
    uint32_t arena_allow_io;
    uint32_t saved_kernel_sp;
    uint8_t  mem[MEM_SIZE];
} VMSnapshot;

static bool save_snapshot(const VM *vm, const char *path) {
    if (!path) return false;
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    VMSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    snap.magic = SNAP_MAGIC;
    snap.version = SNAP_VER;
    memcpy(snap.r, vm->r, sizeof(vm->r));
    snap.pc = vm->pc;
    snap.flags = vm->flags;
    snap.ticks = vm->ticks;
    snap.seed = vm->seed;
    snap.arena_budget = vm->arena_budget;
    snap.arena_rem = vm->arena_rem;
    snap.arena_exec_min = vm->arena_exec_min;
    snap.arena_exec_max = vm->arena_exec_max;
    snap.arena_write_min = vm->arena_write_min;
    snap.arena_write_max = vm->arena_write_max;
    snap.arena_allow_io = vm->arena_allow_io;
    snap.saved_kernel_sp = vm->saved_kernel_sp;
    memcpy(snap.mem, vm->mem, MEM_SIZE);
    size_t written = fwrite(&snap, 1, sizeof(snap), f);
    fclose(f);
    return written == sizeof(snap);
}

static bool load_snapshot(VM *vm, const char *path) {
    if (!path) return false;
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    VMSnapshot snap;
    size_t got = fread(&snap, 1, sizeof(snap), f);
    fclose(f);
    if (got != sizeof(snap) || snap.magic != SNAP_MAGIC || snap.version != SNAP_VER) {
        return false;
    }
    memcpy(vm->r, snap.r, sizeof(vm->r));
    vm->pc = snap.pc;
    vm->flags = snap.flags;
    vm->ticks = snap.ticks;
    vm->seed = snap.seed;
    vm->arena_budget = snap.arena_budget;
    vm->arena_rem = snap.arena_rem;
    vm->arena_exec_min = snap.arena_exec_min;
    vm->arena_exec_max = snap.arena_exec_max;
    vm->arena_write_min = snap.arena_write_min;
    vm->arena_write_max = snap.arena_write_max;
    vm->arena_allow_io = snap.arena_allow_io;
    vm->saved_kernel_sp = snap.saved_kernel_sp;
    memcpy(vm->mem, snap.mem, MEM_SIZE);
    return true;
}

static inline bool is_arena_active(const VM *vm) {
    return vm->arena_budget > 0;
}

static struct termios orig_termios;
static bool termios_enabled = false;

static void disable_raw_mode(void) {
    if (termios_enabled) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
        termios_enabled = false;
    }
}

static void enable_raw_mode(void) {
    if (!isatty(STDIN_FILENO)) return;
    tcgetattr(STDIN_FILENO, &orig_termios);
    atexit(disable_raw_mode);
    struct termios raw = orig_termios;
    raw.c_lflag &= ~(ECHO | ICANON);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
    termios_enabled = true;
}

static int fd_has_bytes(int fd, int min_bytes) {
    if (fd < 0) return 0;
    fd_set rfds;
    struct timeval tv = {0, 0};
    FD_ZERO(&rfds);
    FD_SET(fd, &rfds);
    if (select(fd + 1, &rfds, NULL, NULL, &tv) <= 0) return 0;
    (void)min_bytes;
    return 1;
}

static int stdin_has_data(void) {
    return fd_has_bytes(STDIN_FILENO, 1);
}

static inline int32_t sign_ext18(uint32_t val) {
    val &= 0x3FFFF;
    if (val & 0x20000) {
        return (int32_t)(val | 0xFFFC0000);
    }
    return (int32_t)val;
}

static void trigger_fault(VM *vm, const char *kind, uint32_t addr) {
    uint32_t handler = (uint32_t)vm->mem[IVT_FAULT] |
                       ((uint32_t)vm->mem[IVT_FAULT + 1] << 8) |
                       ((uint32_t)vm->mem[IVT_FAULT + 2] << 16) |
                       ((uint32_t)vm->mem[IVT_FAULT + 3] << 24);
    if (handler != 0) {
        if (is_arena_active(vm) && vm->saved_kernel_sp != 0) {
            vm->r[15] = vm->saved_kernel_sp;
        }
        vm->flags &= ~FLAG_IE;
        vm->arena_rem = vm->arena_budget;
        vm->arena_budget = 0;
        vm->pc = handler;
        vm->faulted = true;
        return;
    }
    fprintf(stderr, "\n[VM FAULT] %s: 0x%04X at PC=0x%04X\n", kind, addr, vm->pc);
    vm->running = false;
    vm->faulted = true;
}

static bool check_write_bounds(VM *vm, uint32_t addr, uint32_t size) {
    if (vm->dual_channel == DUAL_CH_INQUIRY) {
        if (addr == MMIO_UART_TX || addr == MMIO_SYS_HALT ||
            addr == MMIO_DUAL_CHANNEL || addr == MMIO_DUAL_ASSERT) {
            return true;
        }
        uint32_t end = (size <= MEM_SIZE && addr <= MEM_SIZE - size) ? (addr + size - 1) : MEM_SIZE;
        bool on_stack = (addr >= ARENA_STACK_MIN && end <= 0xEFFFu);
        if (!on_stack) {
            vm->dual_faults++;
            trigger_fault(vm, "Dual-Channel Inquiry read-only violation", addr);
            return false;
        }
    }
    if (!is_arena_active(vm)) return true;
    if (addr == MMIO_UART_TX && vm->arena_allow_io != 0) return true;
    if (addr >= 0xF000) {
        trigger_fault(vm, "Sandbox MMIO write", addr);
        return false;
    }
    if (addr > MEM_SIZE || size > MEM_SIZE - addr) {
        trigger_fault(vm, "Sandbox write overflow", addr);
        return false;
    }
    uint32_t end = addr + size - 1;
    bool in_stack = (addr >= ARENA_STACK_MIN && end <= (ARENA_STACK_MAX + 3));
    bool in_tape  = (vm->arena_exec_max > vm->arena_exec_min &&
                     addr >= vm->arena_exec_min &&
                     end < vm->arena_exec_max);
    bool in_field = (vm->arena_write_max >= vm->arena_write_min &&
                     vm->arena_write_max != 0 &&
                     addr >= vm->arena_write_min &&
                     end <= vm->arena_write_max);
    if (!in_stack && !in_tape && !in_field) {
        trigger_fault(vm, "Sandbox write violation", addr);
        return false;
    }
    return true;
}

static uint32_t mem_read32(VM *vm, uint32_t addr) {
    if (addr == MMIO_UART_STATUS) {
        return stdin_has_data() ? 1 : 0;
    }
    if (addr == MMIO_UART_RX) {
        uint8_t ch = 0;
        if (stdin_has_data()) {
            if (read(STDIN_FILENO, &ch, 1) == 1) {
                return (uint32_t)ch;
            }
        }
        return 0;
    }
    if (addr == MMIO_TIMER_TICK) {
        return (uint32_t)(vm->ticks & 0xFFFFFFFF);
    }
    if (addr == MMIO_ARENA_BUDGET) {
        return vm->arena_budget;
    }
    if (addr == MMIO_ARENA_REM) {
        return vm->arena_rem;
    }
    if (addr == MMIO_PEER_STATUS) {
        if (fd_has_bytes(vm->peer_in_fd, 4)) return 1;
        if (vm->peer_udp_fd >= 0 && fd_has_bytes(vm->peer_udp_fd, 4)) return 1;
        return 0;
    }
    if (addr == MMIO_PEER_RX) {
        uint32_t word = 0;
        if (vm->peer_in_fd >= 0 && fd_has_bytes(vm->peer_in_fd, 4)) {
            ssize_t r = read(vm->peer_in_fd, &word, 4);
            if (r == 4) return word;
        }
        if (vm->peer_udp_fd >= 0 && fd_has_bytes(vm->peer_udp_fd, 4)) {
            ssize_t r = recvfrom(vm->peer_udp_fd, &word, 4, 0, NULL, NULL);
            if (r == 4) return word;
        }
        return 0;
    }
    if (addr == MMIO_SEED) {
        return vm->seed;
    }
    if (addr == MMIO_DUAL_CHANNEL) {
        return vm->dual_channel;
    }
    if (addr == MMIO_DUAL_ASSERT) {
        return vm->dual_assert_ok;
    }
    if (addr == MMIO_DUAL_FAULTS) {
        return vm->dual_faults;
    }
    if (addr + 3 >= MEM_SIZE) {
        trigger_fault(vm, "Read32 out of bounds", addr);
        return 0;
    }
    return (uint32_t)vm->mem[addr] |
           ((uint32_t)vm->mem[addr + 1] << 8) |
           ((uint32_t)vm->mem[addr + 2] << 16) |
           ((uint32_t)vm->mem[addr + 3] << 24);
}

static void mem_write32(VM *vm, uint32_t addr, uint32_t val) {
    if (!check_write_bounds(vm, addr, 4)) return;
    if (addr == MMIO_UART_TX) {
        putchar((char)(val & 0xFF));
        fflush(stdout);
        return;
    }
    if (addr == MMIO_SYS_HALT) {
        if (val != 0) vm->running = false;
        return;
    }
    if (addr == MMIO_ARENA_BUDGET)    { vm->arena_budget = val; return; }
    if (addr == MMIO_ARENA_EXEC_MIN)  { vm->arena_exec_min = val; return; }
    if (addr == MMIO_ARENA_EXEC_MAX)  { vm->arena_exec_max = val; return; }
    if (addr == MMIO_ARENA_WRITE_MIN) { vm->arena_write_min = val; return; }
    if (addr == MMIO_ARENA_WRITE_MAX) { vm->arena_write_max = val; return; }
    if (addr == MMIO_ARENA_ALLOW_IO)  { vm->arena_allow_io = val; return; }
    if (addr == MMIO_ARENA_ENTER) {
        if (val > 0) {
            vm->saved_kernel_sp = vm->r[15];
            vm->r[15] = ARENA_STACK_MAX;
            vm->arena_budget = val + 1;
            vm->pc = vm->arena_exec_min;
        } else {
            vm->arena_budget = 0;
        }
        return;
    }
    if (addr == MMIO_SNAP_SAVE) {
        if (val != 0 && vm->snap_dump_path) {
            save_snapshot(vm, vm->snap_dump_path);
        }
        return;
    }
    if (addr == MMIO_DUAL_ASSERT) {
        if (val == 0) {
            vm->dual_assert_ok = 0;
            trigger_fault(vm, "Dual-Channel assertion failed", addr);
        } else {
            vm->dual_assert_ok = 1;
        }
        return;
    }
    if (addr == MMIO_DUAL_CHANNEL) {
        if (val == DUAL_CH_LOCKED && vm->dual_assert_ok == 0) {
            trigger_fault(vm, "Dual-Channel Lock denied (assert unverified)", addr);
            return;
        }
        vm->dual_channel = val;
        return;
    }
    if (addr == MMIO_PEER_TX) {
        if (vm->peer_out_fd >= 0) {
            ssize_t ignored = write(vm->peer_out_fd, &val, 4);
            (void)ignored;
        }
        if (vm->peer_udp_fd >= 0 && vm->has_udp_dst) {
            ssize_t ignored = sendto(vm->peer_udp_fd, &val, 4, 0,
                                     (const struct sockaddr *)&vm->peer_udp_dst,
                                     sizeof(vm->peer_udp_dst));
            (void)ignored;
        }
        return;
    }
    if (addr + 3 >= MEM_SIZE) {
        trigger_fault(vm, "Write32 out of bounds", addr);
        return;
    }
    vm->mem[addr]     = (uint8_t)(val & 0xFF);
    vm->mem[addr + 1] = (uint8_t)((val >> 8) & 0xFF);
    vm->mem[addr + 2] = (uint8_t)((val >> 16) & 0xFF);
    vm->mem[addr + 3] = (uint8_t)((val >> 24) & 0xFF);
}

static uint8_t mem_read8(VM *vm, uint32_t addr) {
    if (addr == MMIO_UART_STATUS || addr == MMIO_UART_RX || addr == MMIO_TIMER_TICK) {
        return (uint8_t)(mem_read32(vm, addr) & 0xFF);
    }
    if (addr >= MEM_SIZE) {
        trigger_fault(vm, "Read8 out of bounds", addr);
        return 0;
    }
    return vm->mem[addr];
}

static void mem_write8(VM *vm, uint32_t addr, uint8_t val) {
    if (!check_write_bounds(vm, addr, 1)) return;
    if (addr == MMIO_UART_TX) {
        putchar((char)val);
        fflush(stdout);
        return;
    }
    if (addr == MMIO_SYS_HALT) {
        if (val != 0) vm->running = false;
        return;
    }
    if (addr >= MEM_SIZE) {
        trigger_fault(vm, "Write8 out of bounds", addr);
        return;
    }
    vm->mem[addr] = val;
}

static void push32(VM *vm, uint32_t val) {
    vm->r[15] -= 4;
    mem_write32(vm, vm->r[15], val);
}

static uint32_t pop32(VM *vm) {
    if (is_arena_active(vm) &&
        (vm->r[15] < ARENA_STACK_MIN || vm->r[15] > ARENA_STACK_MAX)) {
        trigger_fault(vm, "Sandbox stack read violation", vm->r[15]);
        return 0;
    }
    uint32_t val = mem_read32(vm, vm->r[15]);
    vm->r[15] += 4;
    return val;
}

static void update_cmp_flags(VM *vm, int32_t a, int32_t b) {
    int32_t res = a - b;
    vm->flags &= FLAG_IE; // Preserve Interrupt Enable bit
    if (res == 0) vm->flags |= FLAG_Z;
    if (res < 0)  vm->flags |= FLAG_N;
    if ((uint32_t)a < (uint32_t)b) vm->flags |= FLAG_C;
}

static void vm_step(VM *vm) {
    vm->faulted = false;

    if (is_arena_active(vm)) {
        if ((vm->pc & 3) != 0 || vm->pc < vm->arena_exec_min || vm->pc > vm->arena_exec_max) {
            trigger_fault(vm, "Sandbox PC out of bounds", vm->pc);
            return;
        }
    } else if ((vm->flags & FLAG_IE) && timer_irq_pending) {
        // Check parasitic host timer interrupt (SIGALRM) only outside sandbox
        timer_irq_pending = 0;
        uint32_t handler = mem_read32(vm, IVT_TIMER);
        if (handler != 0) {
            push32(vm, vm->flags);
            push32(vm, vm->pc);
            vm->flags &= ~FLAG_IE;
            vm->pc = handler;
            return;
        }
    }

    uint32_t inst = mem_read32(vm, vm->pc);
    if (!vm->running || vm->faulted) return;

    uint32_t op  = (inst >> 26) & 0x3F;
    uint32_t rd  = (inst >> 22) & 0x0F;
    uint32_t rs1 = (inst >> 18) & 0x0F;
    uint32_t rs2 = (inst >> 14) & 0x0F;
    int32_t  imm = sign_ext18(inst & 0x3FFFF);
    uint32_t uimm = inst & 0x3FFFF;

    vm->pc += 4;
    vm->ticks++;

    switch (op) {
        case OP_NOP:
            break;
        case OP_HLT:
            if (is_arena_active(vm)) {
                trigger_fault(vm, "HLT inside sandbox", vm->pc - 4);
            } else {
                vm->running = false;
            }
            break;
        case OP_MOV:
            vm->r[rd] = vm->r[rs1];
            break;
        case OP_LDI:
            vm->r[rd] = (uint32_t)imm;
            break;
        case OP_ADD:
            vm->r[rd] = vm->r[rs1] + vm->r[rs2];
            break;
        case OP_ADDI:
            vm->r[rd] = vm->r[rs1] + (uint32_t)imm;
            break;
        case OP_SUB:
            vm->r[rd] = vm->r[rs1] - vm->r[rs2];
            break;
        case OP_MUL:
            vm->r[rd] = vm->r[rs1] * vm->r[rs2];
            break;
        case OP_AND:
            vm->r[rd] = vm->r[rs1] & vm->r[rs2];
            break;
        case OP_OR:
            vm->r[rd] = vm->r[rs1] | vm->r[rs2];
            break;
        case OP_XOR:
            vm->r[rd] = vm->r[rs1] ^ vm->r[rs2];
            break;
        case OP_SHL:
            vm->r[rd] = vm->r[rs1] << (vm->r[rs2] & 31);
            break;
        case OP_SHR:
            vm->r[rd] = vm->r[rs1] >> (vm->r[rs2] & 31);
            break;
        case OP_CMP:
            update_cmp_flags(vm, (int32_t)vm->r[rs1], (int32_t)vm->r[rs2]);
            break;
        case OP_CMPI:
            update_cmp_flags(vm, (int32_t)vm->r[rd], imm);
            break;
        case OP_LD:
            vm->r[rd] = mem_read32(vm, vm->r[rs1] + (uint32_t)imm);
            break;
        case OP_ST:
            mem_write32(vm, vm->r[rs1] + (uint32_t)imm, vm->r[rd]);
            break;
        case OP_LDB:
            vm->r[rd] = (uint32_t)mem_read8(vm, vm->r[rs1] + (uint32_t)imm);
            break;
        case OP_STB:
            mem_write8(vm, vm->r[rs1] + (uint32_t)imm, (uint8_t)(vm->r[rd] & 0xFF));
            break;
        case OP_PUSH:
            push32(vm, vm->r[rd]);
            break;
        case OP_POP:
            vm->r[rd] = pop32(vm);
            break;
        case OP_JMP:
            vm->pc = uimm;
            break;
        case OP_JEQ:
            if (vm->flags & FLAG_Z) vm->pc = uimm;
            break;
        case OP_JNE:
            if (!(vm->flags & FLAG_Z)) vm->pc = uimm;
            break;
        case OP_JLT:
            if (vm->flags & FLAG_N) vm->pc = uimm;
            break;
        case OP_JGT:
            if (!(vm->flags & FLAG_Z) && !(vm->flags & FLAG_N)) vm->pc = uimm;
            break;
        case OP_CALL:
            push32(vm, vm->pc);
            vm->pc = uimm;
            break;
        case OP_RET: {
            uint32_t ret_pc = pop32(vm);
            if (!vm->faulted) vm->pc = ret_pc;
            break;
        }
        case OP_SYSCALL: {
            uint32_t handler = mem_read32(vm, IVT_SYSCALL);
            if (handler == 0) {
                trigger_fault(vm, "Unhandled SYSCALL", 0);
            } else if (is_arena_active(vm)) {
                if (vm->saved_kernel_sp != 0) {
                    vm->r[15] = vm->saved_kernel_sp;
                }
                vm->arena_rem = vm->arena_budget - 1;
                vm->arena_budget = 0;
                vm->flags &= ~FLAG_IE;
                vm->pc = handler;
            } else {
                push32(vm, vm->flags);
                push32(vm, vm->pc);
                if (!vm->faulted) vm->pc = handler;
            }
            break;
        }
        case OP_IRET: {
            if (is_arena_active(vm)) {
                trigger_fault(vm, "IRET inside sandbox", op);
                break;
            }
            uint32_t ret_pc = pop32(vm);
            uint32_t ret_fl = pop32(vm);
            if (!vm->faulted) {
                vm->pc = ret_pc;
                vm->flags = ret_fl;
            }
            break;
        }
        case OP_STI:
            if (is_arena_active(vm)) {
                trigger_fault(vm, "STI inside sandbox", op);
            } else {
                vm->flags |= FLAG_IE;
            }
            break;
        case OP_CLI:
            if (is_arena_active(vm)) {
                trigger_fault(vm, "CLI inside sandbox", op);
            } else {
                vm->flags &= ~FLAG_IE;
            }
            break;
        default:
            trigger_fault(vm, "Illegal opcode", op);
            break;
    }

    if (!vm->faulted && is_arena_active(vm)) {
        if (--vm->arena_budget == 0) {
            trigger_fault(vm, "Arena budget exhausted", vm->pc);
        }
    }
}

static int setup_udp_peer(const char *spec, struct sockaddr_in *dst_out, bool *has_dst) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", spec);
    char *c1 = strchr(buf, ':');
    if (!c1) return -1;
    *c1 = '\0';
    char *c2 = strchr(c1 + 1, ':');
    if (!c2) return -1;
    *c2 = '\0';

    int local_port = atoi(buf);
    const char *remote_host = c1 + 1;
    int remote_port = atoi(c2 + 1);

    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return -1;

    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in local_addr;
    memset(&local_addr, 0, sizeof(local_addr));
    local_addr.sin_family = AF_INET;
    local_addr.sin_addr.s_addr = htonl(INADDR_ANY);
    local_addr.sin_port = htons((uint16_t)local_port);
    if (bind(fd, (struct sockaddr *)&local_addr, sizeof(local_addr)) < 0) {
        close(fd);
        return -1;
    }

    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    memset(dst_out, 0, sizeof(*dst_out));
    dst_out->sin_family = AF_INET;
    dst_out->sin_port = htons((uint16_t)remote_port);
    struct hostent *he = gethostbyname(remote_host);
    if (he && he->h_addrtype == AF_INET) {
        memcpy(&dst_out->sin_addr, he->h_addr, (size_t)he->h_length);
        *has_dst = true;
    } else if (inet_aton(remote_host, &dst_out->sin_addr) != 0) {
        *has_dst = true;
    }
    return fd;
}

int main(int argc, char **argv) {
    const char *img_path = NULL;
    const char *peer_in_path = NULL;
    const char *peer_out_path = NULL;
    const char *udp_spec = NULL;
    const char *snap_load_path = NULL;
    const char *snap_dump_path = NULL;
    uint32_t seed = 0x24681357;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            peer_in_path = argv[++i];
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            peer_out_path = argv[++i];
        } else if (strcmp(argv[i], "-u") == 0 && i + 1 < argc) {
            udp_spec = argv[++i];
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            seed = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "-L") == 0 && i + 1 < argc) {
            snap_load_path = argv[++i];
        } else if (strcmp(argv[i], "-D") == 0 && i + 1 < argc) {
            snap_dump_path = argv[++i];
        } else if (!img_path) {
            img_path = argv[i];
        }
    }

    if (!img_path && !snap_load_path) {
        fprintf(stderr, "Usage: %s [-i in_fifo] [-o out_fifo] [-u lport:rhost:rport] [-s seed|0] [-L load_snap] [-D dump_snap] <image.bin>\n", argv[0]);
        return 1;
    }

    if (seed == 0) {
        struct timeval tv;
        gettimeofday(&tv, NULL);
        seed = ((uint32_t)tv.tv_usec << 12) ^ (uint32_t)tv.tv_sec ^ ((uint32_t)getpid() * 0x9E3779B1u);
        if (seed == 0) seed = 0x13572468u;
    }

    VM *vm = calloc(1, sizeof(VM));
    if (!vm) {
        return 1;
    }

    if (snap_load_path) {
        if (!load_snapshot(vm, snap_load_path)) {
            fprintf(stderr, "Failed to load snapshot: %s\n", snap_load_path);
            free(vm);
            return 1;
        }
    } else {
        FILE *f = fopen(img_path, "rb");
        if (!f) {
            perror("Failed to open image");
            free(vm);
            return 1;
        }
        size_t n = fread(vm->mem, 1, MEM_SIZE, f);
        fclose(f);
        if (n == 0) {
            fprintf(stderr, "Empty image file.\n");
            free(vm);
            return 1;
        }
        vm->seed = seed;
        vm->pc = 0x1000;
        vm->r[15] = 0xEFFC;
    }

    vm->peer_in_fd = peer_in_path ? open(peer_in_path, O_RDWR | O_NONBLOCK) : -1;
    vm->peer_out_fd = peer_out_path ? open(peer_out_path, O_RDWR | O_NONBLOCK) : -1;
    vm->peer_udp_fd = udp_spec ? setup_udp_peer(udp_spec, &vm->peer_udp_dst, &vm->has_udp_dst) : -1;
    if (udp_spec && vm->peer_udp_fd < 0) {
        perror("Failed to setup UDP peer socket");
    }
    vm->snap_dump_path = snap_dump_path;
    vm->running = true;

    signal(SIGPIPE, SIG_IGN);
    enable_raw_mode();

    // Parasitize macOS host timer (SIGALRM every 10ms) to drive VM interrupts
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sigalrm_handler;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGALRM, &sa, NULL);

    struct itimerval itv;
    itv.it_interval.tv_sec = 0;
    itv.it_interval.tv_usec = 10000; // 10ms (100Hz)
    itv.it_value = itv.it_interval;
    setitimer(ITIMER_REAL, &itv, NULL);

    while (vm->running) {
        vm_step(vm);
        if ((vm->ticks & 0x3FFFF) == 0) {
            usleep(10);
        }
    }

    disable_raw_mode();
    if (snap_dump_path && !vm->faulted) {
        if (!save_snapshot(vm, snap_dump_path)) {
            fprintf(stderr, "Failed to save snapshot: %s\n", snap_dump_path);
        }
    }
    if (vm->peer_in_fd >= 0) close(vm->peer_in_fd);
    if (vm->peer_out_fd >= 0) close(vm->peer_out_fd);
    if (vm->peer_udp_fd >= 0) close(vm->peer_udp_fd);
    free(vm);
    return 0;
}
