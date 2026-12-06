; ============================================================================
; drivers/nvidia_gb20x/gb20x_m1.inc - Milestone 8.2/8.3: GB202 GSP cold boot
;
; GB202 boots GSP through the FSP chain of trust (as NVIDIA's open driver
; 610.43.02 does: kgspPrepareForBootstrap_GH100 / kgspBootstrap_GH100 /
; kfspSendBootCommands_GH100). No FWSEC, no Booter:
;   1. build GSP-RM structures (radix3 .fwimage, .fwsignature_gb20x, message
;      queues, LibOS log regions, GSP_ARGUMENTS_CACHED) - upstream helpers
;   2. GspFwWprMeta (sizes only; FSP/FMC lay out WPR2), GSP_FMC_BOOT_PARAMS
;   3. NVDM COT payload v2 (signed GSP-FMC image hash/pkey/sig) over FSP EMEM
;      channel 0, read the FSP response (errorCode must be 0)
;   4. wait for the PRI target mask release, queue SET_SYSTEM_INFO and
;      SET_REGISTRY, wait for RISC-V PRIV lockdown release
;   5. FALCON_OS = 0, then wait for GSP_INIT_DONE (0x1001) on the status queue
; Byte layouts and values: .planning spec82.md (from the 610.43.02 source).
; Entry: r14 = BAR0. gpu_bar0/1/3, gpu_ecam, gpu_pci_record set by the probe.
; ============================================================================

%define GB_WPR2_ADDR_HI         0x0088a828
%define GB_FBHUB0_FLUSH_LO      0x008a1d58
%define GB_FBHUB0_FLUSH_HI      0x008a1d5c
%define GB_FSP_EMEMC0           0x008f2ac0
%define GB_FSP_EMEMD0           0x008f2ac4
%define GB_FSP_QHEAD0           0x008f2c00
%define GB_FSP_QTAIL0           0x008f2c04
%define GB_FSP_MHEAD0           0x008f2c80
%define GB_FSP_MTAIL0           0x008f2c84
%define GB_GSP_FMC_ERROR        0x000014dc      ; NV_PBUS_SW_SCRATCH(0x37)
%define GB_GSP_MB0              0x00110040
%define GB_GSP_MB1              0x00110044
%define GB_GSP_OS               0x00110080
%define GB_GSP_HWCFG2           0x001100f4
%define GB_GSP_RV_CPUCTL        0x00111388
%define GB_COT_DWORDS           217             ; 8-byte MCTP/NVDM header + 860-byte payload
%define GB_FMC_BUF_SIZE         0x47000
%define GB_TSC_5S               15000000000
%define GB_TSC_10S              30000000000

; rax = TSC
gb_tsc:
    rdtsc
    shl rdx,32
    or rax,rdx
    ret

; copy rcx bytes rsi -> rdi
%macro gb_copy 3
    lea rdi,[%1]
    lea rsi,[%2]
    mov ecx,%3
    rep movsb
%endmacro

gb20x_boot_gsp:
    push rbx
    push rbp
    push r12
    push r13
    push r15

    ; --- WPR2 must be down (COT with WPR2 up needs a full reset first) ---
    mov eax,[r14+GB_WPR2_ADDR_HI]
    show32 k_gb_wpr2,eax
    call nl
    and eax,0xfffffff0
    jnz .err_wpr

    ; === 1. GSP-RM structures (as upstream M1b) ===
    mov r12,[payloads+16]
    add r12,[fw_ranges+0]
    lea r13,[fw_frames]
    mov ebx,[fw_frame_count]
    cmp ebx,20563
    je .radix_build
.radix_copy:
    call frame_alloc
    test rax,rax
    jz .err_build
    mov [r13+rbx*8],rax
    mov rdi,rax
    mov rsi,rbx
    shl rsi,12
    add rsi,r12
    mov ecx,512
    rep movsq
    inc ebx
    mov [fw_frame_count],ebx
    cmp ebx,20563
    jb .radix_copy
.radix_build:
    lea rdi,[fw_tables]
    mov esi,43*4096
    mov rdx,rdi
    mov rcx,r13
    mov r8d,20563
    call radix3_build
    cmp eax,43*4096
    jne .err_build

    ; .fwsignature_gb20x -> 4K-aligned gsp_sig_buf (zero tail for the 256-B round-up)
    lea rdi,[gsp_sig_buf]
    xor eax,eax
    mov ecx,16384/8
    rep stosq
    mov rsi,[payloads+16]
    add rsi,[fw_ranges+32]
    mov rcx,[fw_ranges+40]
    cmp rcx,16384-256
    ja .err_build
    lea rdi,[gsp_sig_buf]
    rep movsb
    show64 k_gb_sig_sz,[fw_ranges+40]
    call nl

    ; message queues: 129-entry page table + CMDQ @+0x1000 + STATQ @+0x41000
    lea rdi,[gsp_mq_buf]
    xor eax,eax
    mov ecx,(129*4096)/8
    rep stosq
    lea rdi,[gsp_mq_buf]
    mov rax,rdi
    mov ecx,129
.mq_pt:
    mov [rdi],rax
    add rdi,8
    add rax,4096
    dec ecx
    jnz .mq_pt
    lea rdi,[gsp_mq_buf+0x1000]
    call queue_init

    ; LIBOS3 log buffers with PTE arrays
    lea rdi,[gsp_log_init]
    xor eax,eax
    mov ecx,(4*65536 + 2*262144 + 5*4096)/8
    rep stosq
    lea rdi,[gsp_log_init]
    mov ecx,16
    call m1_fill_log_ptes
    lea rdi,[gsp_log_intr]
    mov ecx,64
    call m1_fill_log_ptes
    lea rdi,[gsp_log_rm]
    mov ecx,64
    call m1_fill_log_ptes
    lea rdi,[gsp_log_mnoc]
    mov ecx,16
    call m1_fill_log_ptes
    lea rdi,[gsp_log_dbg]
    mov ecx,16
    call m1_fill_log_ptes
    lea rdi,[gsp_log_root]
    mov ecx,1
    call m1_fill_log_ptes
    lea rdi,[gsp_log_rmon]
    mov ecx,1
    call m1_fill_log_ptes
    lea rdi,[gsp_log_krnl]
    mov ecx,16
    call m1_fill_log_ptes

    ; GSP_ARGUMENTS_CACHED
    lea rdi,[gsp_args_cached]
    lea rsi,[gsp_mq_buf]
    lea rdx,[gsp_zero8]
    call cached_args
    mov byte [gsp_args_cached+80],1
    lea rax,[gsp_rm_mon_buf]
    mov [gsp_args_cached+120],rax
    mov qword [gsp_args_cached+128],4096

    ; LibosMemoryRegionInitArgument table
    lea rdi,[gsp_libos_args]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
%macro gb_region 4
    lea rdi,[gsp_libos_args+%1*32]
    lea rsi,[%2]
    lea rdx,[%3]
    mov ecx,%4
    call libos_region
%endmacro
    gb_region 0,k_tag_loginit,gsp_log_init,65536
    gb_region 1,k_tag_logintr,gsp_log_intr,262144
    gb_region 2,k_tag_logrm,gsp_log_rm,262144
    gb_region 3,k_tag_logmnoc,gsp_log_mnoc,65536
    gb_region 4,k_tag_logdbg,gsp_log_dbg,65536
    gb_region 5,k_tag_logroot,gsp_log_root,4096
    gb_region 6,k_tag_logrmon,gsp_log_rmon,4096
    gb_region 7,k_tag_logkrnl,gsp_log_krnl,65536
    gb_region 8,k_tag_rmargs,gsp_args_cached,4096

    ; === 2a. GspFwWprMeta (kgspPopulateWprMeta_GH100) ===
    lea rdi,[gsp_wpr_meta]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    lea rdi,[gsp_wpr_meta]
    mov rax,0xdc3aae21371a60b3
    mov [rdi+0x00],rax                  ; magic
    mov qword [rdi+0x08],1              ; revision
    lea rax,[fw_tables]
    mov [rdi+0x10],rax                  ; sysmemAddrOfRadix3Elf
    mov rax,[fw_ranges+8]
    mov [rdi+0x18],rax                  ; sizeOfRadix3Elf
    lea rax,[gb202_rmboot_img]
    mov [rdi+0x20],rax                  ; sysmemAddrOfBootloader
    mov qword [rdi+0x28],GB_RMBOOT_SIZE ; 0x47000
    mov qword [rdi+0x30],0xf200         ; bootloaderCodeOffset (monitorCodeOffset)
    mov qword [rdi+0x38],0xa00          ; bootloaderDataOffset (monitorDataOffset)
    mov qword [rdi+0x40],0              ; bootloaderManifestOffset
    lea rax,[gsp_sig_buf]
    mov [rdi+0x48],rax                  ; sysmemAddrOfSignature
    mov rax,[fw_ranges+40]
    add rax,255
    and rax,-256
    mov [rdi+0x50],rax                  ; sizeOfSignature (ALIGN_UP 256)
    mov qword [rdi+0x68],0x300000       ; nonWprHeapSize
    mov qword [rdi+0x80],0x8700000      ; gspFwHeapSize (135 MiB, 32 GB board)
    mov qword [rdi+0xa0],0x100000       ; frtsSize
    mov qword [rdi+0xc0],0x20000        ; vgaWorkspaceSize
    lea rax,[gb_crashq]
    mov [rdi+0xe0],rax                  ; sysmemAddrOfCrashReportQueue
    mov qword [rdi+0xe8],0x1000
    mov dword [rdi+0xf4],0x019a0000     ; pmuReservedSize

    ; === 2b. GSP_FMC_BOOT_PARAMS (kgspSetupGspFmcArgs_GH100) ===
    lea rdi,[gb_fmc_params]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    lea rdi,[gb_fmc_params]
    mov dword [rdi+0x08],1              ; bootGspRmParams.target = COHERENT_SYSTEM
    mov dword [rdi+0x0c],0x100          ; gspRmDescSize
    lea rax,[gsp_wpr_meta]
    mov [rdi+0x10],rax                  ; gspRmDescOffset
    mov byte [rdi+0x24],1               ; bIsGspRmBoot
    mov dword [rdi+0x28],2              ; gspRmParams.target = NONCOHERENT_SYSTEM
    lea rax,[gsp_libos_args]
    mov [rdi+0x30],rax                  ; bootArgsOffset

    ; FMC image -> zero-padded 4K-aligned buffer
    lea rdi,[gb_fmc_buf]
    xor eax,eax
    mov ecx,GB_FMC_BUF_SIZE/8
    rep stosq
    gb_copy gb_fmc_buf,gb202_fmc_img,GB_FMC_SIZE

    ; === 2c. Sysmem flush buffer (kmemsysProgramSysmemFlushBuffer_GB10B; GB20x binds it) ===
    ; Left at 0, GSP-RM init returns NV_ERR_INVALID_STATE (0x40).
    lea rax,[gb_flushbuf]               ; 4K-aligned, identity-mapped (PA == VA)
    mov rdx,rax
    shr rdx,32
    and edx,0xfffff
    mov [r14+GB_FBHUB0_FLUSH_HI],edx
    and eax,0xffffff00
    mov [r14+GB_FBHUB0_FLUSH_LO],eax
    show32 k_gb_flush,[r14+GB_FBHUB0_FLUSH_LO]
    show32 k_gb_flushhi,[r14+GB_FBHUB0_FLUSH_HI]
    call nl

    ; === 3a. COT packet: MCTP header + NVDM header + NVDM_PAYLOAD_COT ===
    lea rdi,[gb_cot_pkt]
    xor eax,eax
    mov ecx,1024/8
    rep stosq
    lea rdi,[gb_cot_pkt]
    mov dword [rdi+0],0xc0000001        ; SOM|EOM, VERSION=1
    mov dword [rdi+4],0x1410de7e        ; NVDM COT, vendor 0x10de, type 0x7e
    mov word [rdi+8+0x000],2            ; version
    mov word [rdi+8+0x002],0x035c       ; size = 860
    lea rax,[gb_fmc_buf]
    mov [rdi+8+0x004],rax               ; gspFmcSysmemOffset
    mov qword [rdi+8+0x018],0x01bc0000  ; frtsVidmemOffset (from end of FB)
    mov dword [rdi+8+0x020],0x00100000  ; frtsVidmemSize
    lea rax,[gb_fmc_params]
    mov [rdi+8+0x354],rax               ; gspBootArgsSysmemOffset
    gb_copy gb_cot_pkt+8+0x024,gb202_fmc_hash,GB_FMC_HASH_SIZE
    gb_copy gb_cot_pkt+8+0x054,gb202_fmc_pkey,GB_FMC_PKEY_SIZE
    gb_copy gb_cot_pkt+8+0x1d4,gb202_fmc_sig,GB_FMC_SIG_SIZE

    lea rax,[gb_fmc_params]
    show64 k_gb_bootargs,rax
    lea rax,[gsp_wpr_meta]
    show64 k_m1_wpr_pa,rax
    lea rax,[gb_fmc_buf]
    show64 k_gb_fmcbuf,rax
    call nl

    ; === 3b. Send COT over FSP EMEM channel 0 ===
    mov eax,[r14+GB_FSP_BOOT_SCRATCH]
    and eax,0xff
    cmp eax,0xff
    jne .err_fspboot
    mov dword [r14+GB_GSP_FMC_ERROR],0
    mov dword [r14+GB_GSP_FMC_ERROR],0

    call gb_tsc
    mov r15,rax
.can_send:
    mov eax,[r14+GB_FSP_QHEAD0]
    cmp eax,[r14+GB_FSP_QTAIL0]
    jne .cs_wait
    mov eax,[r14+GB_FSP_MHEAD0]
    cmp eax,[r14+GB_FSP_MTAIL0]
    je .cs_ok
.cs_wait:
    pause
    call gb_tsc
    sub rax,r15
    mov rbx,GB_TSC_5S
    cmp rax,rbx
    jb .can_send
    jmp .err_cansend
.cs_ok:
    mov dword [r14+GB_FSP_EMEMC0],0x01000000   ; offset 0, AINCW
    lea rsi,[gb_cot_pkt]
    mov ecx,GB_COT_DWORDS
.emem_wr:
    mov eax,[rsi]
    mov [r14+GB_FSP_EMEMD0],eax
    add rsi,4
    dec ecx
    jnz .emem_wr
    show32 k_gb_ememc,[r14+GB_FSP_EMEMC0]
    mov dword [r14+GB_FSP_QTAIL0],(GB_COT_DWORDS*4 - 4)   ; tail first
    mov dword [r14+GB_FSP_QHEAD0],0                       ; head write notifies FSP
    say k_gb_cot_sent

    ; === 3c. FSP response ===
    call gb_tsc
    mov r15,rax
.rsp_wait:
    mov eax,[r14+GB_FSP_MHEAD0]
    cmp eax,[r14+GB_FSP_MTAIL0]
    jne .rsp_avail
    pause
    call gb_tsc
    sub rax,r15
    mov rbx,GB_TSC_10S
    cmp rax,rbx
    jb .rsp_wait
    jmp .err_rsp_to
.rsp_avail:
    mov ebx,[r14+GB_FSP_MHEAD0]
    mov ecx,[r14+GB_FSP_MTAIL0]
    sub ecx,ebx
    add ecx,4                           ; bytes
    show32 k_gb_rsp_sz,ecx
    call nl
    cmp ecx,64
    jbe .rsp_szok
    mov ecx,64
.rsp_szok:
    shr ecx,2
    mov dword [r14+GB_FSP_EMEMC0],0x02000000   ; offset 0, AINCR
    lea rdi,[gb_resp]
.emem_rd:
    mov eax,[r14+GB_FSP_EMEMD0]
    mov [rdi],eax
    add rdi,4
    dec ecx
    jnz .emem_rd
    mov [r14+GB_FSP_MTAIL0],ebx         ; ack: tail = head, then head = head
    mov [r14+GB_FSP_MHEAD0],ebx
    show32 k_gb_r0,[gb_resp+0]
    show32 k_gb_r1,[gb_resp+4]
    show32 k_gb_r2,[gb_resp+8]
    show32 k_gb_r3,[gb_resp+12]
    show32 k_gb_r4,[gb_resp+16]
    call nl
    cmp dword [gb_resp+4],0x1510de7e
    jne .err_rsp
    cmp dword [gb_resp+12],0x14
    jne .err_rsp
    cmp dword [gb_resp+16],0
    jne .err_rsp
    say k_gb_cot_ok

    ; === 4a. PRI target mask release ===
    call gb_tsc
    mov r15,rax
.tm_wait:
    mov eax,[r14+GB_GSP_HWCFG2]
    test eax,eax
    jz .tm_spin
    and eax,0xffffff00
    cmp eax,0xbadf4100
    jne .tm_ok
.tm_spin:
    pause
    call gb_tsc
    sub rax,r15
    mov rbx,GB_TSC_5S
    cmp rax,rbx
    jb .tm_wait
    jmp .err_tm
.tm_ok:
    show32 k_gb_tm_ok,[r14+GB_GSP_HWCFG2]
    show32 k_gsp_mb0,[r14+GB_GSP_MB0]
    show32 k_gb_mb1,[r14+GB_GSP_MB1]
    call nl

    ; === 4b. SET_SYSTEM_INFO + SET_REGISTRY into the command queue ===
    mov dword [gsp_tx_seq],0
    mov dword [gsp_rpc_seq],0
    lea rdi,[gsp_sysinfo_in]
    xor eax,eax
    mov ecx,128/8
    rep stosq
    lea rdi,[gsp_sysinfo_in]
    mov rax,[gpu_bar0]
    mov [rdi+0],rax
    mov rax,[gpu_bar1]
    mov [rdi+8],rax
    mov rax,[gpu_bar3]
    mov [rdi+16],rax
    mov qword [rdi+24],0
    mov rbx,[gpu_pci_record]
    movzx eax,word [rbx+2]
    shl rax,32
    movzx edx,word [rbx]
    shr dl,3
    or rax,rdx
    mov [rdi+32],rax
    lea rax,[gsp_notify_buf]
    mov [rdi+48],rax
    mov rax,0x00007ffffffff000
    mov [rdi+72],rax
    mov dword [rdi+80],0x00088000
    mov dword [rdi+84],0x00001000
    mov rbx,[gpu_ecam]
    mov eax,[rbx+0x00]
    mov [rdi+88],eax
    mov eax,[rbx+0x2c]
    mov [rdi+92],eax
    movzx eax,byte [rbx+0x08]
    mov [rdi+96],eax
    mov byte [rdi+100],0
    mov byte [rdi+101],1
    mov byte [rdi+102],0
    mov byte [rdi+103],1
    mov dword [rdi+104],3
    mov qword [rdi+108],4096
    lea rdi,[gsp_sysinfo_buf]
    lea rsi,[gsp_sysinfo_in]
    call system_info
    mov qword [gsp_sysinfo_buf+112],1
    mov rbx,[gpu_ecam]
    movzx ecx,byte [rbx+0x34]
    and ecx,0xfc
.find_pcie_cap:
    test ecx,ecx
    jz .pcie_cap_done
    mov al,[rbx+rcx]
    cmp al,0x10
    je .pcie_cap_found
    movzx ecx,byte [rbx+rcx+1]
    and ecx,0xfc
    jmp .find_pcie_cap
.pcie_cap_found:
    mov eax,[rbx+rcx+0x0c]
    mov [gsp_sysinfo_buf+900],eax
    mov eax,[rbx+rcx+0x28]
    mov [gsp_sysinfo_buf+940],eax
.pcie_cap_done:
    lea rdi,[gsp_sysinfo_buf]
    mov esi,SYSTEM_BYTES
    mov edx,RPC_FN_SET_SYSTEM_INFO
    xor ecx,ecx
    call gsp_send_rpc
    test eax,eax
    jz .err_rpc
    lea rdi,[gsp_reg_tbl_default]
    mov esi,GSP_REG_TBL_BYTES
    mov edx,RPC_FN_SET_REGISTRY
    xor ecx,ecx
    call gsp_send_rpc
    test eax,eax
    jz .err_rpc
    mov r14,[gpu_bar0]
    say k_m1_rpcs_sent

    ; === 4c. RISC-V PRIV lockdown release (or FMC error) ===
    call gb_tsc
    mov r15,rax
.ld_wait:
    mov eax,[r14+GB_GSP_MB0]
    lea rdx,[gb_fmc_params]
    cmp eax,edx
    jne .ld_check
    shr rdx,32
    cmp [r14+GB_GSP_MB1],edx
    je .ld_spin                         ; FMC still echoing boot-args PA: handoff in progress
.ld_check:
    test dword [r14+GB_GSP_HWCFG2],0x2000
    jz .ld_released
    test eax,eax
    jnz .ld_released                    ; mailbox0 error code
.ld_spin:
    pause
    call gb_tsc
    sub rax,r15
    mov rbx,GB_TSC_10S
    cmp rax,rbx
    jb .ld_wait
    say k_gb_ld_to
.ld_released:
    show32 k_gb_hwcfg2,[r14+GB_GSP_HWCFG2]
    show32 k_gsp_mb0,[r14+GB_GSP_MB0]
    show32 k_gb_mb1,[r14+GB_GSP_MB1]
    show32 k_gb_fmcerr,[r14+GB_GSP_FMC_ERROR]
    show32 k_gsp_rv,[r14+GB_GSP_RV_CPUCTL]
    call nl
    test dword [r14+GB_GSP_HWCFG2],0x2000
    jnz .err_ld
    cmp dword [r14+GB_GSP_FMC_ERROR],0
    jne .err_ld
    cmp dword [r14+GB_GSP_MB0],0
    jne .err_ld
    say k_gb_ld_ok
    mov dword [r14+GB_GSP_OS],0         ; FALCON_OS = appVersion 0
    test dword [r14+GB_GSP_RV_CPUCTL],0x80
    jz .err_ld

    ; === 5. GSP-RM status queue + GSP_INIT_DONE (milestone 8.3) ===
    call gb_tsc
    mov r15,rax
.wait_statq:
    lfence
    lea rdi,[gsp_mq_buf+0x41000]
    call queue_header_valid
    test eax,eax
    jnz .statq_ready
    pause
    call gb_tsc
    sub rax,r15
    mov rbx,GB_TSC_10S
    cmp rax,rbx
    jb .wait_statq
    say k_m1_statq_to
    jmp .dump_logs
.statq_ready:
    say k_m1_statq_ok
    call gb_tsc
    mov r15,rax
.poll_ev:
    lea rdi,[gsp_mq_buf+0x41000]
    lea rsi,[gsp_mq_buf+0x1000]
    lea rdx,[gsp_rx_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz .ev_spin
    mov ebx,[gsp_rx_wire+16+12]
    show32 k_m1_ev_fn,ebx
    show32 k_m1_ev_len,[gsp_rx_wire+16+8]
    show32 k_m1_ev_res,[gsp_rx_wire+16+16]
    call nl
    lea rsi,[gsp_rx_wire+16+32]         ; first 16 payload dwords after rpc header
    mov ecx,16
.ev_dump:
    push rcx
    push rsi
    mov eax,[rsi]
    call hex
    mov al,' '
    call emit
    pop rsi
    pop rcx
    add rsi,4
    loop .ev_dump
    call nl
    cmp ebx,RPC_EV_GSP_INIT_DONE
    je .init_done
    jmp .poll_ev
.ev_spin:
    pause
    call gb_tsc
    sub rax,r15
    mov rbx,GB_TSC_10S*2
    cmp rax,rbx
    jb .poll_ev
    say k_m1_init_to
    jmp .dump_logs
.init_done:
    say k_m1_init_done
    mov eax,[gsp_rx_wire+16+16]
    call hex
    call nl
    say k_gb_83_ok
    cmp dword [gsp_rx_wire+16+16],0
    jne .out
    mov r12,[gpu_bar0]
    show32 k_gb_flo,[r12+0xb83080]
    show32 k_gb_fhi,[r12+0xb83084]
    show32 k_gb_finfo,[r12+0xb83090]
    show32 k_gb_fst,[r12+0xb83094]
    call nl
    call gb_dump_fecs
    call ga102_run_m2                   ; milestone 8.4
    test eax,eax
    jz .out
    say k_gb_84_ok
%ifdef QWEN35_ENGINE
    call ga102_run_qwen35               ; milestone 8.5
%endif
    jmp .out

.dump_logs:
    mov r14,[gpu_bar0]
    show32 k_gsp_rv,[r14+GB_GSP_RV_CPUCTL]
    show32 k_gsp_mb0,[r14+GB_GSP_MB0]
    show32 k_gb_mb1,[r14+GB_GSP_MB1]
    call nl
    show64 k_m1_log0,[gsp_log_init]
    show64 k_m1_log1,[gsp_log_intr]
    show64 k_m1_log2,[gsp_log_rm]
    show64 k_m1_logk,[gsp_log_krnl]
    call nl
    jmp .out

.err_wpr:      say k_gb_e_wpr
               jmp .out
.err_build:    say k_gb_e_build
               jmp .out
.err_fspboot:  say k_gb_e_fspboot
               jmp .fsp_dump
.err_cansend:  say k_gb_e_cansend
               jmp .fsp_dump
.err_rsp_to:   say k_gb_e_rsp_to
               jmp .fsp_dump
.err_rsp:      say k_gb_e_rsp
               jmp .fsp_dump
.err_tm:       say k_gb_e_tm
               jmp .fsp_dump
.err_rpc:      say k_gb_e_rpc
               jmp .out
.err_ld:       say k_gb_e_ld
.fsp_dump:
    mov r14,[gpu_bar0]
    show32 k_gb_fsp_scr,[r14+GB_FSP_BOOT_SCRATCH]
    show32 k_gb_err0,[r14+GB_FSP_ERR_SCRATCH+0]
    show32 k_gb_err1,[r14+GB_FSP_ERR_SCRATCH+4]
    show32 k_gb_err2,[r14+GB_FSP_ERR_SCRATCH+8]
    show32 k_gb_err3,[r14+GB_FSP_ERR_SCRATCH+12]
    call nl
    show32 k_gb_sg3_0,[r14+0x8f0330]
    show32 k_gb_sg3_1,[r14+0x8f0334]
    show32 k_gb_sg3_2,[r14+0x8f0338]
    show32 k_gb_sg3_3,[r14+0x8f033c]
    show32 k_gb_fmcerr,[r14+GB_GSP_FMC_ERROR]
    call nl
    show32 k_gb_qh,[r14+GB_FSP_QHEAD0]
    show32 k_gb_qt,[r14+GB_FSP_QTAIL0]
    show32 k_gb_mh,[r14+GB_FSP_MHEAD0]
    show32 k_gb_mt,[r14+GB_FSP_MTAIL0]
    show32 k_gb_hwcfg2,[r14+GB_GSP_HWCFG2]
    call nl
.out:
    pop r15
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

k_gb_wpr2:     db `GB202: WPR2_ADDR_HI=`,0
k_gb_sig_sz:   db `GB202: GSP-RM radix3 built, .fwsignature_gb20x bytes=`,0
k_gb_bootargs: db `GB202: FMC boot params=`,0
k_gb_fmcbuf:   db ` FMC image=`,0
k_gb_ememc:    db `GB202: EMEMC after COT write=`,0
k_gb_cot_sent: db ` -> COT sent to FSP\r\n`,0
k_gb_rsp_sz:   db `GB202: FSP response bytes=`,0
k_gb_r0:       db `FSP rsp: `,0
k_gb_r1:       db ` `,0
k_gb_r2:       db ` task=`,0
k_gb_r3:       db ` cmd=`,0
k_gb_r4:       db ` errorCode=`,0
k_gb_cot_ok:   db `GB202: FSP ACCEPTED COT (errorCode 0) - milestone 8.2 handshake OK\r\n`,0
k_gb_tm_ok:    db `GB202: GSP PRI target mask released, HWCFG2=`,0
k_gb_mb1:      db ` MB1=`,0
k_gb_ld_to:    db `GB202: lockdown wait timed out\r\n`,0
k_gb_fmcerr:   db ` FMC_ERR(0x14DC)=`,0
k_gb_ld_ok:    db `GB202: GSP RISC-V lockdown RELEASED, no FMC error - GSP-RM running\r\n`,0
k_gb_83_ok:    db `GB202: milestone 8.3 GSP_INIT_DONE received\r\n`,0
k_gb_flush:    db `GB202: FBHUB0 sysmem flush LO=`,0
k_gb_flo:      db `MMU FAULT addr_lo=`,0
k_gb_fhi:      db ` addr_hi=`,0
k_gb_filo:     db ` inst_lo=`,0
k_gb_fihi:     db ` inst_hi=`,0
k_gb_finfo:    db ` info=`,0
k_gb_fst:      db ` status=`,0
k_gb_walk:     db `GMMU walk VA=`,0
k_gb_wpa:      db ` -> PA=`,0
k_gb_wap:      db ` ap=`,0
k_gb_pde:      db `  entry=`,0
k_gb_grst:     db `PGRAPH_STATUS=`,0
k_gb_fcpu:     db ` FECS_CPUCTL=`,0
k_gb_fmb:      db ` mb=`,0
k_gb_ramin:    db `RAMIN dw128..175:`,0
k_gb_nz:       db `GR pool nonzero qwords=`,0
k_gb_sp:       db ` `,0
k_gb_nzi:      db ` RAMIN nz=`,0
k_gb_nzu:      db ` USERD nz=`,0
k_gb_instpa:   db ` inst_pa=`,0
k_gb_grbuf:    db `M2 GRBUF id=`,0
k_gb_grsz:     db ` size=`,0
k_gb_wfi:      db `M2 GR preemption = WFI/WFI OK`,0
k_gb_fb:       db `FAULTBUF i/lo/hi/get/put/size:`,0
k_gb_fbe:      db ` ent:`,0
k_gb_b2:       db `BAR2 blk lo/hi=`,0
k_gb_b2e:      db ` e=`,0
k_gb_fpa:      db `FAULT ent PA=`,0
k_gb_gsi:      db `GMMU nonreplay fb size/meta=`,0
k_gb_sfb:      db `SHADOW FB register rmSt=`,0
k_gb_sput:     db `SHADOW FB get/put=`,0
k_gb_logput:   db `LOG put=`,0
k_gb_lp_3a: db `LOGPUT@3a=`,0
k_gb_lp_5a: db `LOGPUT@5a=`,0
k_gb_lp_5f2: db `LOGPUT@5f2=`,0
k_gb_lp_5b: db `LOGPUT@5b=`,0
k_gb_lp_5c: db `LOGPUT@5c=`,0
k_gb_lp_5f3: db `LOGPUT@5f3=`,0
k_gb_lp_5g: db `LOGPUT@5g=`,0
k_gb_84_ok:    db `GB202: milestone 8.4 PASS - SM120 kernel ran on the RTX 5090 with zero OS\r\n`,0
k_gb_flushhi:  db ` HI=`,0
k_gb_sg3_0:    db `FSP SG3: `,0
k_gb_sg3_1:    db ` `,0
k_gb_sg3_2:    db ` `,0
k_gb_sg3_3:    db ` `,0
k_gb_qh:       db `FSP QHEAD=`,0
k_gb_qt:       db ` QTAIL=`,0
k_gb_mh:       db ` MHEAD=`,0
k_gb_mt:       db ` MTAIL=`,0
k_gb_e_wpr:    db `GB202 ERROR: WPR2 already up - GPU needs a full reset before COT\r\n`,0
k_gb_e_build:  db `GB202 ERROR: building GSP-RM structures failed\r\n`,0
k_gb_e_fspboot: db `GB202 ERROR: FSP boot not complete before COT\r\n`,0
k_gb_e_cansend: db `GB202 ERROR: FSP EMEM queue not idle\r\n`,0
k_gb_e_rsp_to: db `GB202 ERROR: no FSP response to COT\r\n`,0
k_gb_e_rsp:    db `GB202 ERROR: FSP rejected COT / bad response\r\n`,0
k_gb_e_tm:     db `GB202 ERROR: GSP target mask not released\r\n`,0
k_gb_e_rpc:    db `GB202 ERROR: queueing init RPCs failed\r\n`,0
k_gb_e_ld:     db `GB202 ERROR: GSP lockdown not released / FMC error\r\n`,0

; gb_dump_walk: print the raw v3 entries on the path of two VAs (first GR ctx
; buffer and the pushbuffer) plus gmmu_walk's result. Debug aid for 8.4.
gb_dump_walk:
    push rbx
    push r12
    mov r12,0x0000001800000000
    call .one
    mov r12,0x0000001000020000          ; M2_VA_PB
    call .one
    pop r12
    pop rbx
    ret
.one:
    show64 k_gb_walk,r12
    call nl
    mov rbx,[m2_gmmu_ctx+0]             ; PD0 (identity mapped)
    mov ecx,56
.lvl:
    mov rax,r12
    shr rax,cl
    and eax,511
    cmp ecx,56
    jne .idx
    and eax,1
.idx:
    cmp ecx,21
    je .dual
    mov rax,[rbx+rax*8]
    push rcx
    push rax
    show64 k_gb_pde,rax
    call nl
    pop rax
    pop rcx
    mov rdx,0x000ffffffffff000
    and rax,rdx
    jz .done
    mov rbx,rax
    sub ecx,9
    cmp ecx,20
    jne .lvl
    inc ecx
    jmp .lvl
.dual:
    and eax,255
    shl eax,4
    add rbx,rax
    show64 k_gb_pde,[rbx]
    show64 k_gb_pde,[rbx+8]
    call nl
    mov rax,[rbx+8]
    mov rdx,0x000ffffffffff000
    and rax,rdx
    jz .done
    mov rdx,r12
    shr rdx,12
    and edx,511
    show64 k_gb_pde,[rax+rdx*8]
    call nl
.done:
    lea rdi,[m2_gmmu_ctx]
    mov rsi,r12
    lea rdx,[gb_walk_out]
    call gmmu_walk
    show64 k_gb_wpa,[gb_walk_out]
    show64 k_gb_wap,[gb_walk_out+8]
    call nl
    ret

; gb_dump_fecs: PGRAPH status, FECS CPUCTL and ctxsw mailboxes 0..15
gb_dump_fecs:
    push rbx
    mov rbx,[gpu_bar0]
    show32 k_gb_grst,[rbx+0x400700]
    show32 k_gb_fcpu,[rbx+0x409100]
    call nl
    xor ecx,ecx
.mb:
    push rcx
    show32 k_gb_fmb,[rbx+0x409800+rcx*4]
    pop rcx
    inc ecx
    cmp ecx,16
    jb .mb
    call nl
    pop rbx
    ret

; gb_dump_ramin: RAMIN dwords 128..175 of the compute channel + nonzero-qword count of the GR pool
gb_dump_ramin:
    push rbx
    say k_gb_ramin
    call nl
    mov ebx,128
.dw:
    lea rax,[m2_inst_comp]
    mov eax,[rax+rbx*4]
    call hex
    mov al,' '
    call emit
    inc ebx
    mov eax,ebx
    and eax,7
    jnz .nonl
    call nl
.nonl:
    cmp ebx,176
    jb .dw
    lea rsi,[m2_grctx_mem]
    mov ecx,96*1024*1024/8
    xor ebx,ebx
.nz:
    cmp qword [rsi],0
    je .z
    inc rbx
.z:
    add rsi,8
    dec ecx
    jnz .nz
    show64 k_gb_nz,rbx
    lea rsi,[m2_inst_comp]
    mov ecx,512
    xor ebx,ebx
.nzi:
    cmp qword [rsi],0
    je .zi
    inc rbx
.zi:
    add rsi,8
    dec ecx
    jnz .nzi
    show64 k_gb_nzi,rbx
    lea rsi,[m2_userd_comp]
    mov ecx,64
    xor ebx,ebx
.nzu:
    cmp qword [rsi],0
    je .zu
    inc rbx
.zu:
    add rsi,8
    dec ecx
    jnz .nzu
    show64 k_gb_nzu,rbx
    lea rax,[m2_inst_comp]
    show64 k_gb_instpa,rax
    call nl
    xor ebx,ebx
.rd:
    lea rax,[m2_inst_comp]
    mov eax,[rax+rbx*4]
    test eax,eax
    jz .rdn
    push rax
    mov eax,ebx
    call hex
    mov al,':'
    call emit
    pop rax
    call hex
    mov al,' '
    call emit
.rdn:
    inc ebx
    cmp ebx,1024
    jb .rd
    call nl
    pop rbx
    ret


; gb_dump_grinfo: idx:size/align for nonzero GR ctx buffer info entries 0..0x1f
gb_dump_grinfo:
    push rbx
    xor ebx,ebx
.e:
    lea rax,[m2_grctx_info]
    mov eax,[rax+rbx*8]
    test eax,eax
    jz .n
    mov eax,ebx
    call hex
    mov al,':'
    call emit
    lea rax,[m2_grctx_info]
    mov eax,[rax+rbx*8]
    call hex
    mov al,'/'
    call emit
    lea rax,[m2_grctx_info]
    mov eax,[rax+rbx*8+4]
    call hex
    call nl
.n:
    inc ebx
    cmp ebx,32
    jb .e
    pop rbx
    ret

; gb_dump_faultbuf: VF MMU fault buffers 0/1 (0xB83000+i*32) and up to 8 entries each,
; read through the BAR0 PRAMIN window (XAL_EP_ZB_BAR0_WINDOW 0x10FD40, VRAM only).
gb_dump_faultbuf:
    push rbx
    push r12
    push r13
    push r14
    mov r12,[gpu_bar0]
    xor r13d,r13d                       ; buffer index
.buf:
    say k_gb_fb
    mov eax,r13d
    call hex
    mov ebx,r13d
    shl ebx,5
    add rbx,r12
    mov al,' '
    call emit
    mov eax,[rbx+0xb83000]
    call hex
    mov al,' '
    call emit
    mov eax,[rbx+0xb83004]
    call hex
    mov al,' '
    call emit
    mov eax,[rbx+0xb83008]
    call hex
    mov al,' '
    call emit
    mov eax,[rbx+0xb8300c]
    call hex
    mov al,' '
    call emit
    mov eax,[rbx+0xb83010]
    call hex
    call nl
    mov eax,[rbx+0xb83000]
    test eax,6                          ; aperture must be LOCAL (vidmem)
    jnz .next
    and eax,0xfffff000
    mov edx,[rbx+0xb83004]
    shl rdx,32
    or rax,rdx                          ; buffer PA
    test rax,rax
    jz .next
    mov r14,rax
    shr rax,16
    mov edx,[r12+0x10fd40]
    push rdx
    mov [r12+0x10fd40],eax
    mov eax,[r12+0x10fd40]              ; read back (posting)
    mov rax,r14
    and eax,0xffff
    lea r14,[r12+0x700000+rax]          ; CPU ptr to entry 0 via PRAMIN
    xor ecx,ecx
.ent:
    push rcx
    say k_gb_fbe
    pop rcx
    push rcx
    mov eax,ecx
    call hex
    pop rcx
    xor edx,edx
.dw:
    push rcx
    push rdx
    mov al,' '
    call emit
    pop rdx
    pop rcx
    mov eax,ecx
    shl eax,5
    lea eax,[rax+rdx*4]
    mov eax,[r14+rax]
    push rcx
    push rdx
    call hex
    pop rdx
    pop rcx
    inc edx
    cmp edx,8
    jb .dw
    push rcx
    call nl
    pop rcx
    inc ecx
    cmp ecx,8
    jb .ent
    pop rdx
    mov [r12+0x10fd40],edx
.next:
    inc r13d
    cmp r13d,2
    jb .buf
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; gb_prd64(rdi=PA, esi=0 vidmem via PRAMIN / else identity sysmem) -> rax  (clobbers rdx,r8)
gb_prd64:
    test esi,esi
    jnz .sys
    mov r8,[gpu_bar0]
    mov rax,rdi
    shr rax,16
    mov [r8+0x10fd40],eax
    mov eax,[r8+0x10fd40]
    mov eax,edi
    and eax,0xffff
    lea r8,[r8+0x700000+rax]
    mov eax,[r8]
    mov edx,[r8+4]
    shl rdx,32
    or rax,rdx
    ret
.sys:
    mov rax,[rdi]
    ret

; gb_v3pde: rax=PDE -> r13=table PA, r14d=0 vid/1 sys; CF=1 if invalid
gb_v3pde:
    test al,1
    jnz .bad
    mov edx,eax
    shr edx,1
    and edx,3
    jz .bad
    xor r14d,r14d
    cmp edx,1
    je .ap
    mov r14d,1
.ap:
    mov rdx,0x000ffffffffff000
    and rax,rdx
    mov r13,rax
    clc
    ret
.bad:
    stc
    ret

; gb_bar2_walk(rdi=VA) -> rax=PA (0 = fail), edx=0 vid/1 sys. Prints each entry.
gb_bar2_walk:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r8,[gpu_bar0]
    mov ebx,[r8+0xb80f70]
    mov r15d,[r8+0xb80f74]
    show32 k_gb_b2,ebx
    mov eax,r15d
    call hex
    mov eax,ebx
    and eax,0xfffff000
    shl r15,32
    or rax,r15
    mov r13,rax                         ; inst block PA
    shr ebx,10
    and ebx,3
    xor r14d,r14d
    test ebx,ebx
    jz .ib
    mov r14d,1
.ib:
    lea rdi,[r13+0x200]                 ; RAMIN dw128/129 = PDB
    mov esi,r14d
    call gb_prd64
    push rax
    say k_gb_b2e
    pop rax
    push rax
    call hex
    pop rax
    mov ebx,eax
    and ebx,3
    xor r14d,r14d
    test ebx,ebx
    jz .pd
    mov r14d,1
.pd:
    mov rdx,rax
    shr rdx,32
    shl rdx,32
    and eax,0xfffff000
    or rax,rdx
    mov r13,rax
    mov ecx,56
.lv:
    mov rax,r12
    shr rax,cl
    cmp ecx,21
    je .dual
    cmp ecx,56
    jne .w
    and eax,1
    jmp .g
.w:
    and eax,511
.g:
    lea rdi,[r13+rax*8]
    mov esi,r14d
    push rcx
    call gb_prd64
    push rax
    say k_gb_b2e
    pop rax
    push rax
    call hex
    pop rax
    call gb_v3pde
    pop rcx
    jc .fail
    sub ecx,9
    cmp ecx,20
    jne .lv
    inc ecx
    jmp .lv
.dual:
    and eax,255
    shl eax,4
    mov r15d,eax
    lea rdi,[r13+r15]
    mov esi,r14d
    call gb_prd64
    mov rbx,rax                         ; big half
    lea rdi,[r13+r15+8]
    mov esi,r14d
    call gb_prd64
    mov r15,rax                         ; small half
    say k_gb_b2e
    mov rax,rbx
    call hex
    mov al,'/'
    call emit
    mov rax,r15
    call hex
    test bl,1
    jz .notbig
    mov rax,rbx
    mov ecx,21
    jmp .leaf
.notbig:
    test r15,r15
    jz .bigpt
    mov rax,r15
    call gb_v3pde
    jc .fail
    mov rax,r12
    shr rax,12
    and eax,511
    lea rdi,[r13+rax*8]
    mov ecx,12
    jmp .pte
.bigpt:
    mov rax,rbx
    call gb_v3pde
    jc .fail
    mov rax,r12
    shr rax,16
    and eax,31
    lea rdi,[r13+rax*8]
    mov ecx,16
.pte:
    mov esi,r14d
    push rcx
    call gb_prd64
    push rax
    say k_gb_b2e
    pop rax
    push rax
    call hex
    pop rax
    pop rcx
    test al,1
    jz .fail
.leaf:
    mov edx,eax
    shr edx,1
    and edx,3
    setnz dl
    movzx edx,dl
    mov rbx,0x000ffffffffff000
    and rax,rbx
    mov rbx,1
    shl rbx,cl
    dec rbx
    and rbx,r12
    or rax,rbx
    jmp .out
.fail:
    xor eax,eax
    xor edx,edx
.out:
    push rax
    push rdx
    call nl
    pop rdx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; gb_dump_fault_virt: fault buffer 0 entries 0..1 through BAR2
gb_dump_fault_virt:
    push rbx
    push r12
    push r13
    mov r12,[gpu_bar0]
    mov eax,[r12+0xb83000]
    and eax,0xfffff000
    mov edx,[r12+0xb83004]
    shl rdx,32
    or rax,rdx
    mov rdi,rax
    call gb_bar2_walk
    test rax,rax
    jz .out
    mov rbx,rax
    mov r13d,edx
    push rax
    say k_gb_fpa
    pop rax
    call hex
    call nl
    xor ecx,ecx
.q:
    push rcx
    lea rdi,[rbx+rcx*8]
    mov esi,r13d
    call gb_prd64
    call hex
    mov al,' '
    call emit
    pop rcx
    inc ecx
    cmp ecx,8                           ; entries 0 and 1 (32 B each)
    jb .q
    call nl
.out:
    pop r13
    pop r12
    pop rbx
    ret

; gb_reg_shadow_fb: NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER (24032 B)
; queue header at m2_grctx_mem, packet pages at m2_grctx_mem+2 MiB, RPC body at +64 MiB.
%define GB_SFB_PSIZE 24032
gb_reg_shadow_fb:
    push rbx
    push r12
    push r13
    lea rdi,[m2_params]
    mov rcx,16
    call m2_zero
    mov edi,[m2_static_sum+24]
    mov esi,[m2_static_sum+40]
    mov edx,0x20800a59                  ; INTERNAL_GMMU_GET_STATIC_INFO
    lea rcx,[m2_params]
    mov r8d,16
    call m2_rm_control
    test eax,eax
    jz .out
    show32 k_gb_gsi,[m2_params+8]
    mov eax,[m2_params+12]
    call hex
    call nl
    lea rbx,[m2_grctx_mem]
    mov rdi,rbx
    mov rcx,0x200000+0x1000000
    call m2_zero
    mov eax,[m2_params+8]
    shr eax,5
    mov [rbx+0],rax                     ; Queue.capacity
    mov qword [rbx+24],32               ; Queue.msgSize
    lea r12,[m2_grctx_mem+0x4000000]
    mov rdi,r12
    mov rcx,GB_SFB_PSIZE+40
    call m2_zero
    mov eax,[m2_static_sum+24]
    mov [r12+0],eax
    mov eax,[m2_static_sum+40]
    mov [r12+4],eax
    mov dword [r12+8],0x20800a9d
    mov dword [r12+16],GB_SFB_PSIZE
    lea r13,[r12+40]
    mov [r13+0],rbx                     ; shadowFaultBufferQueuePhysAddr
    mov eax,[m2_params+8]
    mov [r13+8],eax
    mov edx,[m2_params+12]
    mov [r13+12],edx
    add eax,0xfff
    and eax,0xfffff000
    add edx,0xfff
    and edx,0xfffff000
    add eax,edx
    shr eax,12                          ; page count
    cmp eax,3000
    ja .out
    mov ecx,eax
    lea rdx,[m2_grctx_mem+0x200000]
    lea rdi,[r13+16]
.pg:
    mov [rdi],rdx
    add rdi,8
    add rdx,4096
    dec ecx
    jnz .pg
    mov rdi,r12
    mov esi,GB_SFB_PSIZE+40
    mov edx,76                          ; RPC_CONTROL
    call m2_rpc_call
    show32 k_gb_sfb,[gsp_rx_wire+48+12]
    call nl
.out:
    pop r13
    pop r12
    pop rbx
    ret

; gb_dump_shadow: queue get/put + first 3 packets
gb_dump_shadow:
    push rbx
    mov rbx,[gpu_bar0]
    mov eax,[rbx+0x10f810]              ; UFLUSH_L2_FLUSH_DIRTY -> token
    and eax,0x7fffffff
    mov edx,eax
    mov ecx,10000000
.fl:
    mov eax,[rbx+0x10f814]
    test eax,eax
    js .fln
    and eax,0x7fffffff
    cmp eax,edx
    jae .fld
.fln:
    dec ecx
    jnz .fl
.fld:
    lea rbx,[m2_grctx_mem]
    show32 k_gb_sput,[rbx+64]
    mov eax,[rbx+128]
    call hex
    call nl
    lea rbx,[m2_grctx_mem+0x200000]
    xor ecx,ecx
.d:
    push rcx
    mov eax,[rbx+rcx*4]
    call hex
    mov al,' '
    call emit
    pop rcx
    inc ecx
    mov eax,ecx
    and eax,7
    jnz .c
    push rcx
    call nl
    pop rcx
.c:
    cmp ecx,24
    jb .d
    pop rbx
    ret

; gb_dump_log(rdi=libos log buffer, esi=PTE pages): put qword count + last 96 data qwords
gb_dump_log:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,[rdi]                       ; put (qwords)
    mov r13,rdi                         ; put indexes from buffer start
    show64 k_gb_logput,r12
    call nl
    mov ecx,65
    xor edx,edx
.q:
    cmp rcx,r12
    ja .done
    push rcx
    push rdx
    mov rax,[r13+rcx*8]
    call hex
    mov al,' '
    call emit
    pop rdx
    pop rcx
    inc rcx
    inc edx
    test edx,7
    jnz .q
    push rcx
    push rdx
    call nl
    pop rdx
    pop rcx
    jmp .q
.done:
    call nl
    pop r13
    pop r12
    pop rbx
    ret
