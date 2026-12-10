; QMD slot geometry. Ampere: 256 B QMD v03 + cbuf0 at +0x100 (args +0x160) in
; 1 KiB slots. Blackwell (SM120 build): 384 B QMD v05 + cbuf0 at +0x200 holding
; 224 driver dwords, args at +0x380 -> 2 KiB slots.
%ifdef SM120
%include "qmd_v05.inc"
extern g_gpu
%define QSLOT_SHIFT 11
%define QCBUF_OFF 0x200
%define QSCALE 2
%define TRACE_SLOT 0x80000          ; SM120_TRACE: per-QMD serial release slot in ctrl
; Q5_PUT base, FIELD, src32: insert src into a QMD v05 field (clobbers r11d)
%macro Q5_PUT 3
    mov r11d,%3
    and r11d,Q5_%2_MASK
    shl r11d,Q5_%2_SHIFT
    and dword [%1+Q5_%2_DW*4],(~(Q5_%2_MASK<<Q5_%2_SHIFT)) & 0xffffffff
    or [%1+Q5_%2_DW*4],r11d
%endmacro
%macro QMD_MEMBAR_SYS 1
    Q5_PUT %1,CWD_MEMBAR_TYPE,1
%endmacro
%macro QMD_MEMBAR_L1 1
    Q5_PUT %1,CWD_MEMBAR_TYPE,3
%endmacro
; QMD_REL0_ON base, reg64, reg32: release semaphore 0 -> VA in reg64 (clobbered)
%macro QMD_REL0_ON 3
    mov [%1+Q5_RELEASE_SEMAPHORE0_ADDR_LOWER_DW*4],%3
    shr %2,32
    Q5_PUT %1,RELEASE_SEMAPHORE0_ADDR_UPPER,%3
    and dword [%1+Q5_REL0_CTRL_DW*4],(~Q5_REL0_MASK) & 0xffffffff
    or dword [%1+Q5_REL0_CTRL_DW*4],Q5_REL0_ON
%endmacro
%macro QMD_REL0_OFF 1
    and dword [%1+Q5_REL0_CTRL_DW*4],(~Q5_REL0_MASK) & 0xffffffff
%endmacro
%define QMD_REL0_PAYLOAD(b) [b+Q5_RELEASE_SEMAPHORE0_PAYLOAD_LOWER_DW*4]
%define QMD_DEP0_CTRL(b) [b+Q5_DEP0_CTRL_DW*4]
%define QMD_DEP0_PTR(b) [b+Q5_DEPENDENT_QMD0_POINTER_DW*4]
%define QMD_LINK Q5_DEP0_LINK
%macro QMD_DEP0_LINK_SET 1
    or dword QMD_DEP0_CTRL(%1),QMD_LINK
%endmacro
%macro QMD_DEP0_LINK_CLR 1
    and dword QMD_DEP0_CTRL(%1),(~QMD_LINK) & 0xffffffff
%endmacro
%else
%define QSLOT_SHIFT 10
%define QCBUF_OFF 0x100
%define QSCALE 1
%macro QMD_MEMBAR_SYS 1
    mov dword [%1+44],QMD_DW11_SYSMEMBAR
%endmacro
%macro QMD_MEMBAR_L1 1
    mov dword [%1+44],QMD_DW11_FLAGS
%endmacro
%macro QMD_REL0_ON 3
    mov [%1+96],%3
    shr %2,32
    or %3,QMD_REL0_FLAGS_64B
    mov [%1+100],%3
%endmacro
%macro QMD_REL0_OFF 1
    mov dword [%1+100],0
%endmacro
%define QMD_REL0_PAYLOAD(b) [b+104]
%define QMD_DEP0_CTRL(b) [b+QMD_DEP0_CTRL_OFF]
%define QMD_DEP0_PTR(b) [b+QMD_DEP0_PTR_OFF]
%define QMD_LINK QMD_DEP0_LINK
%macro QMD_DEP0_LINK_SET 1
    mov eax,[%1+QMD_DEP0_CTRL_OFF]
    or eax,QMD_DEP0_LINK
    mov [%1+QMD_DEP0_CTRL_OFF],eax
%endmacro
%macro QMD_DEP0_LINK_CLR 1
    mov eax,[%1+QMD_DEP0_CTRL_OFF]
    and eax,~QMD_DEP0_LINK
    mov [%1+QMD_DEP0_CTRL_OFF],eax
%endmacro
%endif
%define QSLOT (1<<QSLOT_SHIFT)
section .rodata
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0
section .bss
ctrl: resq 1
qmd_pool: resq 1
dec_pool: resq 1
sequence: resq 1
pending: resq 1
dec_long: resb 1
dec_ready: resb 1
dec_linked: resb 1
dec_inv_all: resb 1
alignb 8
dec_fwd_cnt: resq 1
dec_tot_cnt: resq 1
alignb 64
qmd_host: resb 4096*QSLOT
program: resq 1
stage: resq 1
weights: resq 1
args: resq 32
grid_y: resd 1
grid_z: resd 1
k_block_x: resd 1
k_regs: resd 1
k_shmem: resd 1
k_smem_cfg: resd 1
k_prefetch: resd 1
section .text
; gpu_init already ranks NVRM CARD_INFO entries by PCI domain/bus/device/function.
device_init:
    call gpu_init
    test rax,rax
    js fail_gpu
%ifdef SM120
    cmp dword [g_gpu+GPU_COMPUTE_CLASS],BLACKWELL_COMPUTE_B
    jne fail_gpu                     ; SM120 build: QMD v05 + translated SASS only
%endif
    mov edi,1048576
    mov esi,1|2|8
    call alloc_checked
    mov [ctrl],rax
    mov edi,(4<<20)*QSCALE
    mov esi,2|8|16                   ; BAR-mapped VRAM for dynamic/prefill QMDs
    call alloc_checked
    mov [qmd_pool],rax
    mov edi,(2<<20)*QSCALE
    mov esi,2|8|16                   ; BAR-mapped VRAM for persistent decode QMD graph
    call alloc_checked
    mov [dec_pool],rax
    mov edi,sass_end
    sub edi,sass_begin
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
    sfence
    mov edi,16<<20
    mov esi,2|16                     ; 16 MiB BAR window, then VRAM-to-VRAM DMA
    call alloc_checked
    mov [stage],rax
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.upload:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .upload
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov byte [dec_ready],0
    mov byte [dec_linked],0
    ret
; Copy to a CPU-visible GPU mapping. Non-temporal stores coalesce the
; write-combined PCIe transactions for both weights and QMDs.
stream_to_gpu:
    mov rcx,rdx
    shr rcx,6
    jz .tail
.stream:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .stream
.tail:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret
alloc_checked:
%ifdef SM120_TRACE
    test esi,1                       ; VRAM -> make CPU-visible (BAR) so buffers can be dumped
    jnz .ta_sys
    or esi,2|16
.ta_sys:
    push rdi
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    push rax
    lea rdi,[ta_msg]
    call sys_write_str
    mov rdi,[rsp]
    call sys_print_u64
    lea rdi,[ta_msg2]
    call sys_write_str
    mov rdi,[rsp+8]
    call sys_print_u64
    lea rdi,[tw_nl]
    call sys_write_str
    pop rax
    pop rdi
    ret
%endif
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret
fail_gpu:
    lea rdi,[bad_gpu]
    jmp fatal

; Legacy 32-thread launch wrapper (used by fallback kernels).
launch:
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
; Configurable launch: EDI = linked SASS symbol, ESI = grid_x.
; Caller fills args, grid_y, grid_z, k_block_x, k_regs, k_shmem, k_smem_cfg, k_prefetch.
; Targets [qmd_pool] unless building persistent decode graph ([build_target_pool]).
launch_ex:
    cmp qword [hc_pend_R],0
    jne hc_launch_hook
launch_ex_go:
%ifdef PROFILE_MTP
    mov rax,[pending]
    cmp eax,4096
    jae bad_shape
    mov [pm_kid+rax*4],edi
%ifdef PROFILE_PF
    mov edx,[pf_tag]
    add [pm_kid+rax*4],edx
%endif
%endif
%ifdef PROFILE_QMD
    mov rax,[pending]
    cmp eax,4096
    jae bad_shape
    mov edx,edi
    or edx,[profile_group]
    mov [profile_ids+rax*4],edx
%endif
    push rbx
    push rsi
    sub edi,sass_begin
    mov rsi,[program]
    add rsi,rdi
    mov ebx,[pending]
    cmp ebx,4096
    jae bad_shape
    shl ebx,QSLOT_SHIFT
    add rbx,qmd_host
%ifdef SM120
    ; QMD v05: copy the static template, then patch per-launch fields.
    push rsi
    mov rdi,rbx
    mov esi,q5_base_template
    mov ecx,Q5_SIZE/8
    rep movsq
    pop rsi
%ifdef SM120_STOP
    ; Debug: drop every launch after serial SM120_STOP (graph ends there).
    cmp qword [trace_serial],SM120_STOP
    jb .stop_ok
    mov byte [trace_stopped],1
    pop rax
    pop rbx
    ret
.stop_ok:
%endif
%if %isdef(SM120_TRACE) || %isdef(BM_KTRACE)
    ; Debug: every QMD releases its launch serial to ctrl+TRACE_SLOT.
    mov rax,rsi
    sub rax,[program]
    mov rdx,[trace_serial]
    inc rdx
    mov [trace_serial],rdx
    mov ecx,edx
    and ecx,0xffff
    mov [trace_off+rcx*4],eax
    mov rax,[ctrl]
    add rax,TRACE_SLOT
    QMD_REL0_ON rbx,rax,eax
    mov QMD_REL0_PAYLOAD(rbx),rdx
%endif
    mov rax,rsi
    shr rax,4
    mov [rbx+Q5_PROGRAM_ADDRESS_LOWER_SHIFTED4_DW*4],eax
    shr rax,32
    Q5_PUT rbx,PROGRAM_ADDRESS_UPPER_SHIFTED4,eax
    mov rax,rsi
    shr rax,8
    mov [rbx+Q5_PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED_DW*4],eax
    shr rax,32
    Q5_PUT rbx,PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED,eax
    mov eax,[k_prefetch]
    shr eax,8
    mov ecx,1
    cmp eax,ecx
    cmovb eax,ecx
    mov ecx,0x1ff
    cmp eax,ecx
    cmova eax,ecx
    Q5_PUT rbx,PROGRAM_PREFETCH_SIZE,eax
    Q5_PUT rbx,CTA_THREAD_DIMENSION0,[k_block_x]
    Q5_PUT rbx,REGISTER_COUNT,[k_regs]
    mov eax,[k_shmem]
    mov ecx,0x400
    cmp eax,ecx
    cmovb eax,ecx
    add eax,127
    shr eax,7
    Q5_PUT rbx,SHARED_MEMORY_SIZE_SHIFTED7,eax
    Q5_PUT rbx,MIN_SM_CONFIG_SHARED_MEM_SIZE,[k_smem_cfg]
    Q5_PUT rbx,TARGET_SM_CONFIG_SHARED_MEM_SIZE,[k_smem_cfg]
    mov eax,[k_smem_cfg]
    and eax,0x3f
    shl eax,17
    and dword [rbx+36*4],~(0x3f<<17)
    or [rbx+36*4],eax               ; MAX_SM_CONFIG_SHARED_MEM_SIZE (QMD v05 MW(1174:1169))
    ; cbuf0 driver window (see sm120.py WINDOW) and zero global-memory descriptor
    mov rax,GPU_SHARED_MEM_WINDOW
    mov [rbx+QCBUF_OFF+0x2f0],rax
    mov rax,GPU_LOCAL_MEM_WINDOW
    mov [rbx+QCBUF_OFF+0x2f8],rax
    mov qword [rbx+QCBUF_OFF+0x358],0
    mov dword [rbx+QCBUF_OFF+0x37c],0xfffdc0
    mov rax,rbx
    sub rax,qmd_host
    add rax,[target_pool]
    cmp qword [pending],0
    je .root5
    mov rdx,rax
    shr rdx,8
    mov QMD_DEP0_PTR(rbx-QSLOT),edx
    or dword QMD_DEP0_CTRL(rbx-QSLOT),QMD_LINK
.root5:
    add rax,QCBUF_OFF
    shr rax,6
    mov [rbx+Q5_CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6_0_DW*4],eax
    shr rax,32
    Q5_PUT rbx,CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6_0,eax
    mov rdx,[target_pool]
    cmp rdx,[qmd_pool]
    jne .cbuf_noinv5
    Q5_PUT rbx,CONSTANT_BUFFER_INVALIDATE_0,1
.cbuf_noinv5:
    pop rax
    mov [rbx+Q5_GRID_WIDTH_DW*4],eax
    Q5_PUT rbx,GRID_HEIGHT,[grid_y]
    Q5_PUT rbx,GRID_DEPTH,[grid_z]
    lea rdi,[rbx+QCBUF_OFF+Q5_PARAM_OFF]
    lea rsi,[args]
    mov ecx,32
    rep movsq
    inc qword [pending]
    pop rbx
    ret
%endif
    mov rdi,rbx
    mov edx,[k_prefetch]
    lea rcx,[rbx+0x100]
    mov r8d,[k_regs]
    mov r9d,[k_shmem]
    call gpu_fill_qmd_base
    ; Override smem_cfg if != 9 (e.g., 17 = 64KB SMEM for HMMA prefill)
    mov eax,[k_smem_cfg]
    cmp eax,9
    je .cfg_ok
    mov ecx,[rbx+17*4]
    and ecx,~(0x3f<<18)
    mov edx,eax
    shl edx,18
    or ecx,edx
    mov [rbx+17*4],ecx
    mov ecx,[rbx+20*4]
    and ecx,~(0x3f<<17)
    shl eax,17
    or ecx,eax
    mov [rbx+20*4],ecx
.cfg_ok:
    mov rax,rbx
    sub rax,qmd_host
    add rax,[target_pool]
    cmp qword [pending],0
    je .root
    mov rdx,rax
    shr rdx,8
    mov QMD_DEP0_PTR(rbx-QSLOT),edx
    or dword QMD_DEP0_CTRL(rbx-QSLOT),QMD_LINK
.root:
    add rax,256
    mov [rbx+32*4],eax
    shr rax,32
    or eax,(0x30<<19)
    mov rdx,[target_pool]
    cmp rdx,[qmd_pool]
    jne .cbuf_noinv
    or eax,(1<<18)
.cbuf_noinv:
    mov [rbx+33*4],eax
    pop rax
    mov [rbx+48],eax
    mov eax,[grid_y]
    mov [rbx+52],eax
    mov eax,[grid_z]
    mov [rbx+56],eax
    mov ax,[k_block_x]
    mov [rbx+74],ax
    lea rdi,[rbx+0x260]
    lea rsi,[args]
    mov ecx,32
    rep movsq
    inc qword [pending]
    pop rbx
    ret

section .bss
target_pool: resq 1
section .text

%ifdef SM120_TRACE
section .rodata
tw_msg: db 'TRACE hang: last completed serial ',0
tw_msg2: db ' kernel_off ',0
tw_msg3: db ' next_off ',0
tw_msg4: db ' emitted ',0
tw_nl: db 10,0
td_sx: db 'BUF sx',0
td_sxn: db 'BUF sx_norm',0
td_sroute: db 'BUF snorm',0
td_sids: db 'BUF sids',0
td_sprob: db 'BUF sprob',0
td_sup: db 'BUF sq',0
td_sqkv: db 'BUF sqkv',0
td_sp: db ' ',0
ta_msg: db 'ALLOC va ',0
ta_msg2: db ' size ',0
section .bss
trace_serial: resq 1
trace_stopped: resb 1
trace_off: resd 65536
section .text
; TDUMP label, bufsym, n: print 'label' then n raw dwords of buffer [bufsym]
%macro TDUMP 3
    lea rdi,[%1]
    call sys_write_str
    xor r12d,r12d
%%l:
    lea rdi,[td_sp]
    call sys_write_str
    mov rax,[%2]
    mov edi,[rax+r12*4]
    call sys_print_u64
    inc r12d
    cmp r12d,%3
    jb %%l
    lea rdi,[tw_nl]
    call sys_write_str
%endmacro
; gpu_wait_u64 with a 5 s timeout that reports the last QMD that completed.
trace_wait:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    call sys_clock_ns
    mov r13,rax
.spin:
    mov ecx,100000
.inner:
    mov rax,[rbx]
    cmp rax,r12
    jae .done
    pause
    dec ecx
    jnz .inner
    call sys_clock_ns
    sub rax,r13
    mov rcx,5000000000
    cmp rax,rcx
    jb .spin
.report:
    lea rdi,[tw_msg]
    call sys_write_str
    mov rax,[ctrl]
    mov rbx,[rax+TRACE_SLOT]
    mov rdi,rbx
    call sys_print_u64
    lea rdi,[tw_msg2]
    call sys_write_str
    mov eax,ebx
    and eax,0xffff
    mov edi,[trace_off+rax*4]
    call sys_print_u64
    lea rdi,[tw_msg3]
    call sys_write_str
    lea eax,[rbx+1]
    and eax,0xffff
    mov edi,[trace_off+rax*4]
    call sys_print_u64
    lea rdi,[tw_msg4]
    call sys_write_str
    mov rdi,[trace_serial]
    call sys_print_u64
    lea rdi,[tw_nl]
    call sys_write_str
    mov r12d,1                       ; dump every emitted serial's kernel offset
.dump:
    cmp r12,[trace_serial]
    ja .dumped
    mov eax,r12d
    and eax,0xffff
    mov edi,[trace_off+rax*4]
    call sys_print_u64
    lea rdi,[tw_nl]
    call sys_write_str
    inc r12
    jmp .dump
.dumped:
    TDUMP td_sx,sx,8
    TDUMP td_sxn,sx_norm,8
    TDUMP td_sroute,snorm,8
    TDUMP td_sids,sids,2
    TDUMP td_sprob,sprob,2
    TDUMP td_sup,sq,8
    TDUMP td_sqkv,sqkv,8
    mov edi,3
    mov eax,231                      ; exit_group
    syscall
.done:
    cmp byte [trace_stopped],0       ; SM120_STOP reached and the graph finished
    jne .report
    pop r13
    pop r12
    pop rbx
    ret
%define GPU_WAIT trace_wait
%elifdef BM_KTRACE
%define GPU_WAIT bm_ktrace_wait
section .rodata
bk_msg: db 10,'KTRACE hang: last serial ',0
bk_msg2: db ' off ',0
bk_msg3: db ' next_off ',0
bk_msg4: db ' emitted ',0
bk_nl: db 10,0
section .bss
trace_serial: resq 1
trace_off: resd 65536
section .text
; gpu_wait_u64 (15 s timeout on bare metal) that reports the last QMD that completed.
bm_ktrace_wait:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    call gpu_wait_u64
    test eax,eax
    jnz .ok
    lea rdi,[bk_msg]
    call sys_write_str
    mov rax,[ctrl]
    mov rbx,[rax+TRACE_SLOT]
    mov rdi,rbx
    call sys_print_u64
    lea rdi,[bk_msg2]
    call sys_write_str
    mov eax,ebx
    and eax,0xffff
    mov edi,[trace_off+rax*4]
    call sys_print_u64
    lea rdi,[bk_msg3]
    call sys_write_str
    lea eax,[rbx+1]
    and eax,0xffff
    mov edi,[trace_off+rax*4]
    call sys_print_u64
    lea rdi,[bk_msg4]
    call sys_write_str
    mov rdi,[trace_serial]
    call sys_print_u64
    lea rdi,[bk_nl]
    call sys_write_str
    xor eax,eax
.ok:
    pop r13
    pop r12
    pop rbx
    ret
%else
%define GPU_WAIT gpu_wait_u64
%endif

; Submit pushbuffer pointing to RDI = root QMD VRAM VA and wait for [sequence].
submit_and_wait:
    push rbx
    mov rbx,rdi
    mov rdi,[ctrl]
    add rdi,0x1000
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call GPU_WAIT
    pop rbx
    ret

; Submit a complete linked dynamic device graph from qmd_host -> qmd_pool.
flush_graph:
    call hc_flush
    push rbx
    mov rbx,[pending]
    test rbx,rbx
    jz .done
%ifdef PROFILE_QMD
    call profile_prepare
%endif
%ifdef PROFILE_PF
    call pf_prepare
    mov rbx,[pending]
%endif
    dec rbx
    shl rbx,QSLOT_SHIFT
    add rbx,qmd_host
    QMD_MEMBAR_SYS rbx
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,0x2000
    QMD_REL0_ON rbx,rax,eax
    mov rax,[sequence]
    mov QMD_REL0_PAYLOAD(rbx),rax
    mov rdx,[pending]
    shl rdx,QSLOT_SHIFT
    mov rdi,[qmd_pool]
    mov esi,qmd_host
    call stream_to_gpu
    mov qword [pending],0
    mov rdi,[qmd_pool]
    call submit_and_wait
%ifdef PROFILE_QMD
    call profile_dump
%endif
%ifdef PROFILE_PF
    call pf_collect
%endif
.done:
    pop rbx
    ret

; Finalize & upload the pre-baked persistent decode QMD graph once into dec_pool.
; Expects [pending] = dec_tot_cnt and [dec_fwd_cnt] already recorded.
; Linked end-to-end by default (dec_linked = 1); slot (dec_fwd_cnt-1) has REL0_EN=0.
bake_decode_pool:
    call hc_flush
    push rbx
    mov rax,[pending]
    mov [dec_tot_cnt],rax
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,QSLOT_SHIFT
    add rbx,qmd_host
    QMD_MEMBAR_SYS rbx
    mov rax,[ctrl]
    add rax,0x2000
    QMD_REL0_ON rbx,rax,eax
    mov qword QMD_REL0_PAYLOAD(rbx),0
    ; Upload entire decode graph to BAR-mapped VRAM ONCE!
    mov rdx,[dec_tot_cnt]
    shl rdx,QSLOT_SHIFT
    mov rdi,[dec_pool]
    mov esi,qmd_host
    call stream_to_gpu
    mov qword [pending],0
    mov byte [dec_ready],1
    mov byte [dec_linked],1
    mov byte [dec_inv_all],1
    pop rbx
    ret

; Execute pre-baked persistent decode graph in ONE BAR0 doorbell ring!
; EDI = run_head (1 = full forward+head+argmax, 0 = forward only).
run_decode_pool:
    push rbx
    push r12
    mov r12d,edi
    call dec_geometry
    cmp al,[dec_long]
    je .geometry_ready
    call build_decode_graph
.geometry_ready:
    inc qword [sequence]
    mov rbx,[dec_fwd_cnt]
    dec rbx
    shl rbx,QSLOT_SHIFT
    add rbx,[dec_pool]
    test r12d,r12d
    jz .fwd_only
    ; Full forward + head + argmax
    cmp byte [dec_linked],1
    je .patch_tot_seq
    ; Relink dec_fwd_cnt-1 -> dec_fwd_cnt and disable its release0 (DW25=0!)
    QMD_REL0_OFF rbx
    QMD_MEMBAR_L1 rbx
    QMD_DEP0_LINK_SET rbx
    mov byte [dec_linked],1
.patch_tot_seq:
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,QSLOT_SHIFT
    add rbx,[dec_pool]
    mov rax,[sequence]
    mov QMD_REL0_PAYLOAD(rbx),rax
    sfence
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret
.fwd_only:
    ; Forward only: unlink dec_fwd_cnt-1 and enable its release0 (DW24..27!)
    cmp byte [dec_linked],0
    je .patch_fwd_seq
    QMD_DEP0_LINK_CLR rbx
    QMD_MEMBAR_SYS rbx
    mov rax,[ctrl]
    add rax,0x2000
    QMD_REL0_ON rbx,rax,eax
    mov byte [dec_linked],0
.patch_fwd_seq:
    mov rax,[sequence]
    mov QMD_REL0_PAYLOAD(rbx),rax
    sfence
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret

; Bake pending QMDs in qmd_host into static BAR-mapped pool RDI. Returns RAX = QMD count.
bake_static_pool:
    call hc_flush
    push rbx
    push r12
    mov r12,rdi
%ifdef PROFILE_MTP
    call pm_bake
%endif
    mov rax,[pending]
    mov rbx,rax
    dec rbx
    shl rbx,QSLOT_SHIFT
    add rbx,qmd_host
    QMD_MEMBAR_SYS rbx
    mov rcx,[ctrl]
    add rcx,0x2000
    QMD_REL0_ON rbx,rcx,ecx
    mov qword QMD_REL0_PAYLOAD(rbx),0
    mov rdx,rax
    shl rdx,QSLOT_SHIFT
    mov rdi,r12
    mov esi,qmd_host
    push rax
    call stream_to_gpu
    pop rax
    mov qword [pending],0
    mov byte [dec_inv_all],1
    pop r12
    pop rbx
    ret

; Execute static BAR-mapped pool RDI with QMD count RSI in ONE BAR0 doorbell ring!
run_static_pool:
    push rbx
%ifdef PROFILE_MTP
    push rdi
%endif
    inc qword [sequence]
    lea rbx,[rsi-1]
    shl rbx,QSLOT_SHIFT
    add rbx,rdi
    mov rax,[sequence]
    mov QMD_REL0_PAYLOAD(rbx),rax
    sfence
    call submit_decode_and_wait
%ifdef PROFILE_MTP
    pop rdi
    call pm_collect
%endif
%ifdef PROFILE_PF
    cmp qword [pf_flushes],0
    je .nopf
    call pf_dump
.nopf:
%endif
    pop rbx
    ret

%ifdef PROFILE_MTP
; ---------------------------------------------------------------------------
; Static-pool profiler. Every QMD but the last carries a REL0 four-word release
; (payload, GPU end timestamp) into ctrl+PM_TS. Pools are identified by VA:
; 0 verify (2048 slots), 1/2 draft0/1 (512), 3..6 restore 0..3 (256).
; ---------------------------------------------------------------------------
PM_TS equ 0x40000
section .bss
pm_kid: resd 4096                       ; kernel symbol per pending QMD
pm_k: resd 4096                         ; kernel symbol per slot
pm_acc: resq 4096                       ; summed ns per slot
pm_n: resq 8                            ; stamped QMDs per pool
pm_runs: resq 8
pm_busy: resq 8
pm_gap: resq 8
pm_last_end: resq 1
pm_rounds: resq 1
pm_toks: resq 1
section .data
pm_bases: dd 0,2048,2560,3072,3328,3584,3840,4096
pm_s_r: db "PM rounds ",0
pm_s_t: db " toks ",0
pm_s_p: db "PP ",0
pm_s_k: db "PK ",0
pm_s_sp: db " ",0
pm_s_nl: db 10,0
section .text
; rdi = pool VA -> eax = pool id (0..6) or -1
pm_id:
    xor eax,eax
    cmp rdi,[mtp_verify_pool]
    je .r
    inc eax
    cmp rdi,[mtp_draft_pool0]
    je .r
    inc eax
    cmp rdi,[mtp_draft_pool1]
    je .r
    xor ecx,ecx
.l:
    cmp rdi,[mtp_rst_pools+rcx*8]
    je .rst
    inc ecx
    cmp ecx,4
    jb .l
    mov eax,-1
.r:
    ret
.rst:
    lea eax,[rcx+3]
    ret

; r12 = pool VA, QMDs pending in qmd_host. Appends the trailing marker
; (keeps the completion release) and stamps QMDs 0..pending-2.
pm_bake:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rdi,r12
    call pm_id
    test eax,eax
    js .out
    mov r8d,eax
    mov qword [pm_n+r8*8],0
    mov qword [pm_runs+r8*8],0           ; rebake: drop this pool's old totals
    mov qword [pm_busy+r8*8],0
    mov qword [pm_gap+r8*8],0
    mov ecx,[pm_bases+r8*4]
.clr:
    mov qword [pm_acc+rcx*8],0
    inc ecx
    cmp ecx,[pm_bases+r8*4+4]
    jb .clr
    mov edi,k_profile_marker
    mov esi,1
    call launch
    mov rbx,[pending]
    dec rbx                             ; stamped count
    mov r9d,[pm_bases+r8*4]             ; base slot
    mov eax,[pm_bases+r8*4+4]
    sub eax,r9d                         ; capacity
    cmp rbx,rax
    ja .out
    mov [pm_n+r8*8],rbx
    mov rdx,[ctrl]
    add rdx,PM_TS
    mov rax,r9
    shl rax,4
    add rdx,rax
    mov rdi,qmd_host
    xor ecx,ecx
.stamp:
    mov rax,rdx
    mov [rdi+Q5_RELEASE_SEMAPHORE0_ADDR_LOWER_DW*4],eax
    shr rax,32
    Q5_PUT rdi,RELEASE_SEMAPHORE0_ADDR_UPPER,eax
    and dword [rdi+Q5_REL0_CTRL_DW*4],(~Q5_REL0_MASK) & 0xffffffff
    or dword [rdi+Q5_REL0_CTRL_DW*4],0x9
    mov eax,[pm_kid+rcx*4]
    lea r10,[r9+rcx]
    mov [pm_k+r10*4],eax
    mov QMD_REL0_PAYLOAD(rdi),rcx
    add rdx,16
    add rdi,1<<QSLOT_SHIFT
    inc ecx
    cmp rcx,rbx
    jb .stamp
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; rdi = pool VA, just completed. Accumulates per-slot and per-pool times.
pm_collect:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call pm_id
    test eax,eax
    js .out
    mov r8d,eax
    mov rbx,[pm_n+r8*8]
    cmp rbx,2
    jb .out
    mov r9d,[pm_bases+r8*4]
    mov rsi,[ctrl]
    add rsi,PM_TS+8
    mov rax,r9
    shl rax,4
    add rsi,rax                         ; rsi -> ts[0]
    mov rax,[rsi]
    mov rdx,[pm_last_end]
    test rdx,rdx
    jz .nogap
    mov r10,rax
    sub r10,rdx
    cmp r10,10000000                    ; ignore >10 ms (between requests)
    jae .nogap
    add [pm_gap+r8*8],r10
.nogap:
    lea rcx,[rbx-1]
    shl rcx,4
    mov rdx,[rsi+rcx]                   ; ts[n-1]
    mov [pm_last_end],rdx
    sub rdx,rax
    add [pm_busy+r8*8],rdx
    inc qword [pm_runs+r8*8]
    mov ecx,1
.acc:
    mov rax,rcx
    shl rax,4
    mov rdx,[rsi+rax]
    sub rdx,[rsi+rax-16]
    lea r10,[r9+rcx]
    add [pm_acc+r10*8],rdx
    inc ecx
    cmp rcx,rbx
    jb .acc
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; rax = tokens produced this round. Dumps every 300 rounds.
pm_round:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    add [pm_toks],rax
    inc qword [pm_rounds]
    cmp qword [pm_rounds],300
    jb .out
    call pm_dump
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

%macro PM_STR 1
    lea rdi,[%1]
    call sys_write_str
%endmacro
%macro PM_U64 1
    mov rdi,%1
    call sys_print_u64
%endmacro

pm_dump:
    push rbx
    push r12
    push r13
    PM_STR pm_s_r
    PM_U64 [pm_rounds]
    PM_STR pm_s_t
    PM_U64 [pm_toks]
    PM_STR pm_s_nl
    xor ebx,ebx
.pool:
    PM_STR pm_s_p
    PM_U64 rbx
    PM_STR pm_s_sp
    PM_U64 [pm_runs+rbx*8]
    PM_STR pm_s_sp
    PM_U64 [pm_busy+rbx*8]
    PM_STR pm_s_sp
    PM_U64 [pm_gap+rbx*8]
    PM_STR pm_s_sp
    PM_U64 [pm_n+rbx*8]
    PM_STR pm_s_nl
    mov r12d,1
.slot:
    cmp r12,[pm_n+rbx*8]
    jae .pool_next
    mov r13d,[pm_bases+rbx*4]
    add r13,r12
    PM_STR pm_s_k
    PM_U64 rbx
    PM_STR pm_s_sp
    PM_U64 r12
    PM_STR pm_s_sp
    mov eax,[pm_k+r13*4]
    sub eax,sass_begin
    PM_U64 rax
    PM_STR pm_s_sp
    PM_U64 [pm_acc+r13*8]
    PM_STR pm_s_nl
    mov qword [pm_acc+r13*8],0
    inc r12
    jmp .slot
.pool_next:
    mov qword [pm_runs+rbx*8],0
    mov qword [pm_busy+rbx*8],0
    mov qword [pm_gap+rbx*8],0
    inc ebx
    cmp ebx,7
    jb .pool
    mov qword [pm_rounds],0
    mov qword [pm_toks],0
    mov qword [pm_last_end],0
    pop r13
    pop r12
    pop rbx
    ret
%endif

%ifdef PROFILE_PF
%ifndef PROFILE_MTP
%error "PROFILE_PF needs PROFILE_MTP"
%endif
PF_TS equ 0x50000
PF_SLOTS equ 0x16000                    ; 2 x kernel image bytes / 16 (MTP-tagged half)
PF_TAG equ 0xb0000
section .bss
pf_ns: resq PF_SLOTS
pf_cnt: resq PF_SLOTS
pf_n: resq 1
pf_tag: resd 1
pf_flushes: resq 1
pf_qmds: resq 1
pf_busy: resq 1
pf_gap: resq 1
pf_toks: resq 1
pf_last_end: resq 1
section .data
pf_s_s: db "PFS ",0
pf_s_k: db "PFK ",0
section .text
; Before a dynamic submit: append the marker and stamp QMDs 0..n-1 (prefill only).
pf_prepare:
    mov qword [pf_n],0
    cmp qword [batch],1
    jbe .ret
    cmp qword [pending],4000
    jae .ret
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rax,[batch]
    add [pf_toks],rax
    mov edi,k_profile_marker
    mov esi,1
    call launch
    mov rbx,[pending]
    dec rbx
    mov [pf_n],rbx
    mov rdx,[ctrl]
    add rdx,PF_TS
    mov rdi,qmd_host
    xor ecx,ecx
.stamp:
    mov rax,rdx
    mov [rdi+Q5_RELEASE_SEMAPHORE0_ADDR_LOWER_DW*4],eax
    shr rax,32
    Q5_PUT rdi,RELEASE_SEMAPHORE0_ADDR_UPPER,eax
    and dword [rdi+Q5_REL0_CTRL_DW*4],(~Q5_REL0_MASK) & 0xffffffff
    or dword [rdi+Q5_REL0_CTRL_DW*4],0x9
    mov QMD_REL0_PAYLOAD(rdi),rcx
    add rdx,16
    add rdi,1<<QSLOT_SHIFT
    inc ecx
    cmp rcx,rbx
    jb .stamp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
.ret:
    ret

; After the wait: QMD i's time = end[i] - end[i-1] (the graph runs in order).
pf_collect:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rbx,[pf_n]
    cmp rbx,2
    jb .out
    mov rsi,[ctrl]
    add rsi,PF_TS+8
    mov rax,[rsi]
    mov rdx,[pf_last_end]
    test rdx,rdx
    jz .nogap
    mov r10,rax
    sub r10,rdx
    cmp r10,2000000000                  ; ignore > 2 s (between requests)
    jae .nogap
    add [pf_gap],r10
.nogap:
    lea rcx,[rbx-1]
    shl rcx,4
    mov rdx,[rsi+rcx]
    mov [pf_last_end],rdx
    sub rdx,rax
    add [pf_busy],rdx
    inc qword [pf_flushes]
    add [pf_qmds],rbx
    mov ecx,1
.acc:
    mov rax,rcx
    shl rax,4
    mov rdx,[rsi+rax]
    sub rdx,[rsi+rax-16]
    mov eax,[pm_kid+rcx*4]
    sub eax,sass_begin
    shr eax,4
    cmp eax,PF_SLOTS
    jae .skip
    add [pf_ns+rax*8],rdx
    inc qword [pf_cnt+rax*8]
.skip:
    inc ecx
    cmp rcx,rbx
    jb .acc
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

pf_dump:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    PM_STR pf_s_s
    PM_U64 [pf_flushes]
    PM_STR pm_s_sp
    PM_U64 [pf_qmds]
    PM_STR pm_s_sp
    PM_U64 [pf_busy]
    PM_STR pm_s_sp
    PM_U64 [pf_gap]
    PM_STR pm_s_sp
    PM_U64 [pf_toks]
    PM_STR pm_s_nl
    xor ebx,ebx
.l:
    cmp qword [pf_cnt+rbx*8],0
    je .n
    PM_STR pf_s_k
    mov rax,rbx
    shl rax,4
    PM_U64 rax
    PM_STR pm_s_sp
    PM_U64 [pf_cnt+rbx*8]
    PM_STR pm_s_sp
    PM_U64 [pf_ns+rbx*8]
    PM_STR pm_s_nl
    mov qword [pf_cnt+rbx*8],0
    mov qword [pf_ns+rbx*8],0
.n:
    inc ebx
    cmp ebx,PF_SLOTS
    jb .l
    xor eax,eax
    mov [pf_flushes],rax
    mov [pf_qmds],rax
    mov [pf_busy],rax
    mov [pf_gap],rax
    mov [pf_toks],rax
    mov [pf_last_end],rax
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret
%endif

; Fast pushbuffer submit for persistent decode pool (INV_GLOBAL_DATA + INV_SKED)
submit_decode_and_wait:
    push rbx
    mov rbx,rdi
    mov rdi,[ctrl]
    add rdi,0x1000
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp byte [dec_inv_all],0
    je .inv_ok
    mov byte [dec_inv_all],0
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv_ok:
    mov [rdi+4],eax
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call GPU_WAIT
    pop rbx
    ret

%ifdef PROFILE_QMD
section .bss
profile_group: resd 1
profile_ids: resd 4096
profile_count: resq 1
section .text
; REL0 format 4 writes a 32-bit payload and the 64-bit GPU end timestamp.
; Append a marker to carry the normal completion semaphore.
profile_prepare:
%ifdef PROFILE_SINGLE
    cmp dword [profile_ids],k_profile_marker
    jne .skip
%else
    cmp qword [batch],1
    jbe .skip
%endif
    mov [profile_count],rbx
    mov edi,k_profile_marker
    mov esi,1
    call launch
    mov rdx,[ctrl]
    add rdx,0x10000
    mov rdi,qmd_host
    xor ecx,ecx
.stamp:
%ifdef SM120
    ; REL0 four-word structure: 32-bit payload + 64-bit end timestamp (ctrl 0x9)
    mov rax,rdx
    mov [rdi+Q5_RELEASE_SEMAPHORE0_ADDR_LOWER_DW*4],eax
    shr rax,32
    Q5_PUT rdi,RELEASE_SEMAPHORE0_ADDR_UPPER,eax
    and dword [rdi+Q5_REL0_CTRL_DW*4],(~Q5_REL0_MASK) & 0xffffffff
    or dword [rdi+Q5_REL0_CTRL_DW*4],0x9
    mov eax,[profile_ids+rcx*4]
    mov QMD_REL0_PAYLOAD(rdi),rax
    add rdx,16
    add rdi,1<<QSLOT_SHIFT
%else
    mov rax,rdx
    mov [rdi+96],eax
    shr rax,32
    or eax,0x00880000
    mov [rdi+100],eax
    mov eax,[profile_ids+rcx*4]
    mov [rdi+104],eax
    add rdx,16
    add rdi,1024
%endif
    inc ecx
    cmp rcx,rbx
    jb .stamp
    inc rbx
.skip:
    ret
profile_dump:
    mov rdx,[profile_count]
    test rdx,rdx
    jz .done
    shl rdx,4
    mov edi,2
    mov rsi,[ctrl]
    add rsi,0x10000
    call sys_write_all
    mov qword [profile_count],0
.done:
    ret
%endif
