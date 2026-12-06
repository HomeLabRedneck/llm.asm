; ============================================================================
; drivers/nvidia_gb20x/gb20x_probe.inc - Milestone 8.1: read-only GB202 probe
;
; Finds an RTX 5090 (10de:2b85) in pci_list, enables PCI memory decode,
; reads the chip ID, waits for the FSP to finish its own boot
; (NV_THERM_I2CS_SCRATCH 0x00AD00BC == 0xFF, as kfspWaitForSecureBoot_GB202
; does) and dumps FSP and GSP state. Only reads GPU registers; the only
; write is the PCI command register (memory space + bus master).
; ============================================================================

%define GB20X_DEV_VENDOR        0x2b8510de
%define GB_FSP_BOOT_SCRATCH     0x00ad00bc      ; NV_THERM_I2CS_SCRATCH
%define GB_FSP_ERR_SCRATCH      0x008f0320      ; NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2(0..3)
%define GB_GSP_FLCN             0x00110000
%define GB_GSP_RISCV            0x00111000

gb20x_probe:
    push rbx
    push r12
    push r13
    push r14
    push r15

    lea r12,[pci_list]
    mov r13d,[pci_count]
    xor ebx,ebx
.find:
    cmp ebx,r13d
    jae .none
    cmp dword [r12+4],GB20X_DEV_VENDOR
    je .found
    add r12,64
    inc ebx
    jmp .find
.none:
    xor eax,eax
    jmp .out

.found:
    say k_gb_found
    ; ECAM address = first MCFG window base + bus<<20 + devfn<<12
    mov rsi,[mcfg]
    mov r15,[rsi+44]
    movzx eax,byte [r12+1]
    shl rax,20
    add r15,rax
    movzx eax,byte [r12]
    shl rax,12
    add r15,rax
    mov ax,[r15+4]
    or ax,0x0006
    mov [r15+4],ax
    movzx esi,word [r15+4]
    lea rdi,[k_pci_cmd]
    call field_reg
    call nl

    mov r14,[r12+8]                     ; BAR0
    mov [gpu_bar0],r14
    mov rax,[r12+16]
    mov [gpu_bar1],rax
    mov rax,[r12+32]
    mov [gpu_bar3],rax
    mov [gpu_ecam],r15
    mov [gpu_pci_record],r12
    show64 k_gpu_bar0,r14
    show64 k_gpu_bar1,[r12+16]
    call nl
    show32 k_pmc0,[r14+0x000000]        ; NV_PMC_BOOT_0
    show32 k_pmc42,[r14+0x000a00]       ; NV_PMC_BOOT_42 (GB202: chip id 29:20 = 0x1B2)
    mov eax,[r14+0x000a00]
    shr eax,20
    and eax,0x3ff
    show32 k_gb_chip,eax
    call nl

    ; Wait up to ~5 s (TSC) for FSP secure boot to report done (0xFF)
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r13,rax
    mov rbx,15000000000
.wait:
    mov eax,[r14+GB_FSP_BOOT_SCRATCH]
    and eax,0xff
    cmp eax,0xff
    je .booted
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r13
    cmp rax,rbx
    jb .wait
    say k_gb_fsp_to
    jmp .dump
.booted:
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r13
    show64 k_gb_fsp_ok,rax
    call nl

.dump:
    show32 k_gb_fsp_scr,[r14+GB_FSP_BOOT_SCRATCH]
    show32 k_gb_err0,[r14+GB_FSP_ERR_SCRATCH+0]
    show32 k_gb_err1,[r14+GB_FSP_ERR_SCRATCH+4]
    show32 k_gb_err2,[r14+GB_FSP_ERR_SCRATCH+8]
    show32 k_gb_err3,[r14+GB_FSP_ERR_SCRATCH+12]
    call nl
    show32 k_gsp_cpu,[r14+GB_GSP_FLCN+0x100]    ; NV_PGSP_FALCON_CPUCTL
    show32 k_gsp_mb0,[r14+GB_GSP_FLCN+0x040]    ; MAILBOX0
    show32 k_gb_hwcfg2,[r14+GB_GSP_FLCN+0x0f4]  ; HWCFG2 (0xBADF41xx while PRIV-locked)
    show32 k_gsp_rv,[r14+GB_GSP_RISCV+0x388]    ; RISCV_CPUCTL
    show32 k_gsp_bcr,[r14+GB_GSP_RISCV+0x668]   ; RISCV_BCR_CTRL
    call nl
    show32 k_pmc_en,[r14+0x000200]              ; NV_PMC_ENABLE
    call nl
    say k_gb_done
    mov eax,[r14+GB_FSP_BOOT_SCRATCH]
    and eax,0xff
    cmp eax,0xff
    jne .skip_boot
    call gb20x_boot_gsp                 ; milestone 8.2/8.3
.skip_boot:
    mov eax,1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

k_gb_found:   db `GB202: RTX 5090 (10de:2b85) found - milestone 8.1 read-only probe\r\n`,0
k_gb_chip:    db ` chip_id=`,0
k_gb_fsp_ok:  db `GB202: FSP secure boot done (0xAD00BC=0xFF) after TSC cycles=`,0
k_gb_fsp_to:  db `GB202: FSP boot NOT done after ~5 s\r\n`,0
k_gb_fsp_scr: db `FSP boot scratch=`,0
k_gb_err0:    db ` FSP err0=`,0
k_gb_err1:    db ` err1=`,0
k_gb_err2:    db ` err2=`,0
k_gb_err3:    db ` err3=`,0
k_gb_hwcfg2:  db ` GSP HWCFG2=`,0
k_gb_done:    db `GB202: 8.1 probe complete (no GPU state changed)\r\n`,0
