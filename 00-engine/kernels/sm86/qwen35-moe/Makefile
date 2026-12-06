BASE := ../dense
SHARED := ../../../../shared
BUILD := build
ASM := nasm $(ASMFLAGS) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
.PHONY: all verify clean
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
$(BUILD)/main.o: main.asm $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print } /^%endmacro/ { macro = 0 }' $< > $@
$(BUILD)/kernels.o: kernels.asm $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm sass_qwen35_ext.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BASE)/nvrm_consts.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm $(ASMFLAGS) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	python3 tests/verify_sass.py $(BUILD)/sm86.bin $(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35

# ---- sm_120 (RTX 50xx) build: QMD v05 host + SM86 kernels translated by
# tools/sass-toolchain/sm120.py. Needs $(BASE)/clcec0qmd.h (NVIDIA open-gpu-doc).
B120 := build120
TC := ../../../tools/sass-toolchain
QMD_HDR ?= $(BASE)/clcec0qmd.h
.PHONY: sm120
sm120: $(B120)/qwen35
$(B120):
	mkdir -p $@
$(B120)/qmd_v05.inc: $(QMD_HDR) $(BASE)/gen_qmd_v05.py | $(B120)
	python3 $(BASE)/gen_qmd_v05.py $(QMD_HDR) $@
$(B120)/main.o: main.asm $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) $(B120)/qmd_v05.inc | $(B120)
	$(ASM) -DSM120 -I$(B120)/ -o $@ $<
# Chunked DeltaNet prefill kernels (SM120 only, generated).
$(BUILD)/delta_chunk.inc: gen_delta_chunk.py | $(BUILD)
	python3 -B gen_delta_chunk.py $@ >/dev/null
# SM86 kernels assembled with -DSM120: SM120-only kernel variants, then translated.
$(B120)/kernels86.o: kernels.asm $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc $(BUILD)/delta_chunk.inc kernels_decode.asm kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm sass_qwen35_ext.inc $(BASE)/sass_sm86.inc | $(B120)
	$(ASM) -DSM120 -o $@ $<
$(B120)/kernels_sm120.asm: $(B120)/kernels86.o $(TC)/sm120.py $(TC)/sm120_link.py | $(B120)
	python3 -B $(TC)/sm120_link.py $< $@ $(B120)/sass_sm120.bin
$(B120)/kernels.o: $(B120)/kernels_sm120.asm
	nasm -Werror -f elf64 -I$(B120)/ -o $@ $<
$(B120)/qwen35: $(B120)/main.o $(B120)/kernels.o $(filter-out $(BUILD)/main.o $(BUILD)/kernels.o,$(OBJS))
	ld -static -nostdlib -z noexecstack -o $@ $^
