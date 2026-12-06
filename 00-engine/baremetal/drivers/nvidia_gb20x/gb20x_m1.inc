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
