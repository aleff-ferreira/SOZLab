"""Language detection, switching, and pt-BR / en-GB copy for the SOZLab pilot."""

import re

LUSOPHONE_COUNTRIES = frozenset({"BR", "PT", "AO", "MZ", "CV", "GW", "ST", "TL", "GQ", "MO"})
DEFAULT_FALLBACK_LANG = "en-GB"

_COUNTRY_RE = re.compile(r"^[A-Z]{2}$")
_UNKNOWN_COUNTRIES = frozenset({"XX", "T1"})


def normalize_lang(raw):
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip().lower().replace("_", "-")
    if val == "pt" or val.startswith("pt-"):
        return "pt-BR"
    if val == "en" or val.startswith("en-"):
        return "en-GB"
    return None


def normalize_country(raw):
    if not raw or not isinstance(raw, str):
        return None
    code = raw.strip().upper()
    if not _COUNTRY_RE.match(code) or code in _UNKNOWN_COUNTRIES:
        return None
    return code


def lang_from_browser(accept_language):
    if not accept_language or not isinstance(accept_language, str):
        return DEFAULT_FALLBACK_LANG
    weighted = []
    for idx, part in enumerate(accept_language.split(",")):
        piece = part.strip()
        if not piece:
            continue
        segments = [s.strip() for s in piece.split(";")]
        tag = segments[0].lower().replace("_", "-")
        q = 1.0
        for seg in segments[1:]:
            if seg.lower().startswith("q="):
                try:
                    parsed = float(seg[2:])
                except ValueError:
                    parsed = 0.0
                if 0.0 <= parsed <= 1.0:
                    q = parsed
                else:
                    q = 0.0
        if q > 0.0:
            weighted.append((tag, q, idx))
    weighted.sort(key=lambda item: (-item[1], item[2]))
    for tag, _, _ in weighted:
        if tag == "pt" or tag.startswith("pt-"):
            return "pt-BR"
        if tag == "en" or tag.startswith("en-"):
            return "en-GB"
    return DEFAULT_FALLBACK_LANG


def resolve_language(explicit=None, country=None, accept_language=None):
    exp = normalize_lang(explicit)
    if exp:
        return exp
    cc = normalize_country(country)
    if cc:
        return "pt-BR" if cc in LUSOPHONE_COUNTRIES else "en-GB"
    return lang_from_browser(accept_language)


def resolve_request_language(request):
    explicit = (
        normalize_lang(request.GET.get("lang"))
        or normalize_lang(request.COOKIES.get("aw_lang"))
    )
    if "HTTP_CF_IPCOUNTRY" in request.META:
        country = normalize_country(request.META.get("HTTP_CF_IPCOUNTRY"))
    else:
        country = normalize_country(request.COOKIES.get("aw_country"))
    accept = request.META.get("HTTP_ACCEPT_LANGUAGE", "")
    return resolve_language(explicit=explicit, country=country, accept_language=accept)


def set_language_cookie(response, request, lang):
    canonical = normalize_lang(lang) or DEFAULT_FALLBACK_LANG
    host = (request.get_host() or "").split(":")[0].lower()
    domain = ".amazoniaworks.com" if (host == "amazoniaworks.com" or host.endswith(".amazoniaworks.com")) else None
    response.set_cookie(
        "aw_lang",
        canonical,
        max_age=31536000,
        path="/",
        domain=domain,
        secure=request.is_secure(),
        httponly=False,
        samesite="Lax",
    )


def django_lang_code(lang):
    return "en-gb" if lang == "en-GB" else "pt-br"


COPY = {
    "pt-BR": {
        "meta_description": "SOZLab — bancada de análise de zonas de ocupação de solvente, tempo de residência e densidade 3D da água em trajetórias moleculares.",
        "lang_switcher_aria": "Escolher idioma",
        "nav_logout": "Sair",
        "footer_repo": "Código e documentação ↗",
        "access_title_register": "Criar conta",
        "access_title_login": "Entrar",
        "access_h1_line1": "A água ao redor",
        "access_h1_line2": "do soluto",
        "access_lead": "Meça a ocupação, o tempo de residência e a densidade da água em uma trajetória molecular.",
        "access_panel_register": "Criar conta de teste",
        "access_panel_login": "Entrar no SOZLab",
        "access_desc_register": "Escolha um usuário e uma senha de pelo menos 12 caracteres. Sua conta dá acesso às suas análises nesta estação.",
        "access_desc_login": "Use sua conta do piloto para executar o exemplo ou analisar seus arquivos GRO e XTC.",
        "access_submit_register": "Criar conta",
        "access_submit_login": "Entrar",
        "access_switch_login": "Já tenho conta",
        "access_switch_register": "Criar conta de teste",
        "plate_alt": "Projeção do soluto sintético em cobre e dos oxigênios de água próximos em verde.",
        "plate_caption": "Exemplo sintético · quadro 120 · zona de 3,5 Å",
        "limit_title": "Muitas tentativas",
        "limit_h1": "Muitas tentativas",
        "limit_body": "Aguarde antes de tentar entrar ou criar outra conta.",
        "limit_back": "Voltar ao acesso",
        "home_title": "Bancada",
        "home_h1": "Bancada de solvatação",
        "home_lead": "Escolha uma trajetória e a distância até o soluto que define a zona de ocupação da água.",
        "home_new": "Nova análise",
        "home_upload_help": "GRO até 512 KiB e XTC até 6 MiB, com a mesma ordem de átomos. Até 6.000 átomos, 1.000 quadros e 400 quadros analisados. A seleção por nome de resíduo aceita até 300 átomos. Águas SOL, WAT, TIP3 ou HOH com oxigênio OW, O ou OH2.",
        "home_gap_help": "Saídas breves podem contar como parte da mesma visita intermitente.",
        "home_submit": "Executar análise",
        "home_sample_h2": "Trajetória de exemplo",
        "home_sample_body": "São 900 moléculas de água em torno de um soluto de 14 átomos. O exemplo tem 200 quadros, separados por 0,5 ps, e usa dinâmica sintética de Langevin.",
        "home_retention": "A estação processa uma análise por vez. Cada conta pode enviar até oito por dia. Os arquivos e resultados ficam disponíveis apenas para sua conta por sete dias.",
        "home_history_h2": "Minhas análises",
        "home_history_empty": "Suas análises aparecerão aqui depois do primeiro envio.",
        "source_demo_title": "Exemplo sintético",
        "source_upload_title": "Trajetória enviada",
        "detail_title": "Resultado",
        "detail_back": "← Bancada",
        "detail_metrics_aria": "Resumo da análise",
        "detail_mean_h2": "Ocupação média",
        "detail_mean_sub_prefix": "moléculas · erro-padrão",
        "detail_se_unavailable": "indisponível",
        "detail_occupied_h2": "Zona ocupada",
        "detail_occupied_sub": "dos quadros analisados",
        "detail_visit_h2": "Visita completa média",
        "detail_visit_sub": "exclui visitas cortadas pela janela",
        "detail_chart_h2": "Água na zona",
        "detail_frames_unit": "quadros",
        "detail_chart_sub": "Moléculas de água por tempo de trajetória (ps)",
        "detail_canvas_aria": "Ocupação da zona por tempo. Use o seletor de quadro ou baixe o CSV para consultar os valores.",
        "detail_inspect_label": "Inspecionar quadro",
        "detail_noscript": "O CSV contém a série completa para consulta.",
        "detail_files_h2": "Arquivos da análise",
        "detail_files_body_base": "O pacote reúne a trajetória, o projeto, o relatório, as tabelas",
        "detail_files_body_density": ", o mapa OpenDX",
        "detail_files_body_end": " e o manifesto de integridade.",
        "detail_dl_zip": "Baixar pacote ZIP",
        "detail_dl_csv": "Baixar série CSV",
        "detail_trust_summary": "Notas de confiança do SOZLab",
        "detail_trust_empty": "O motor não registrou ressalvas para esta análise.",
        "detail_failed_h2": "Falha na análise",
        "detail_back_bench": "Voltar à bancada",
        "detail_pending_body": "A estação da AMAZONIA WORKS processa sua trajetória. Esta página será atualizada automaticamente.",
        "detail_refresh": "Atualizar agora",
        "status_done": "Concluída",
        "status_queued": "Na fila",
        "status_running": "Em processamento",
        "status_failed": "Falhou",
        "form_source_label": "Trajetória",
        "form_source_demo": "Exemplo sintético do SOZLab",
        "form_source_upload": "Meus arquivos GROMACS",
        "form_topology_label": "Topologia GRO",
        "form_trajectory_label": "Trajetória XTC",
        "form_residue_label": "Nome do resíduo do soluto",
        "form_residue_invalid": "Use o nome de um resíduo presente na topologia.",
        "form_residue_missing": "Indique o resíduo que define o centro da zona.",
        "form_cutoff_label": "Raio da zona (Å)",
        "form_stride_label": "Amostragem",
        "form_stride_1": "Todos os quadros",
        "form_stride_2": "A cada 2 quadros",
        "form_stride_4": "A cada 4 quadros",
        "form_stride_10": "A cada 10 quadros",
        "form_gap_label": "Ausência tolerada (ps)",
        "form_density_label": "Incluir mapa de densidade 3D (OpenDX)",
        "form_file_error": "Escolha um arquivo {suffix} de até {max_kib} KiB.",
        "err_active_run": "Aguarde a conclusão da sua análise em andamento.",
        "err_quota": "O limite de análises do piloto foi atingido. Tente novamente mais tarde.",
        "err_411": "Informe o tamanho da requisição.",
        "err_413": "O envio excede o limite do piloto.",
    },
    "en-GB": {
        "meta_description": "SOZLab — workbench for analysing solvent occupancy zones, residence times, and 3D water density along molecular trajectories.",
        "lang_switcher_aria": "Choose language",
        "nav_logout": "Sign out",
        "footer_repo": "Code & documentation ↗",
        "access_title_register": "Create account",
        "access_title_login": "Sign in",
        "access_h1_line1": "Water around",
        "access_h1_line2": "the solute",
        "access_lead": "Measure water occupancy, residence time, and density along a molecular trajectory.",
        "access_panel_register": "Create a pilot account",
        "access_panel_login": "Sign in to SOZLab",
        "access_desc_register": "Choose a username and a password of at least 12 characters. Your account gives access to your analyses on this workstation.",
        "access_desc_login": "Use your pilot account to run the example trajectory or analyse your GRO and XTC files.",
        "access_submit_register": "Create account",
        "access_submit_login": "Sign in",
        "access_switch_login": "I already have an account",
        "access_switch_register": "Create a pilot account",
        "plate_alt": "Projection of the synthetic solute in copper and nearby water oxygens in green.",
        "plate_caption": "Synthetic example · frame 120 · 3.5 Å zone",
        "limit_title": "Too many attempts",
        "limit_h1": "Too many attempts",
        "limit_body": "Please wait before trying to sign in or create another account.",
        "limit_back": "Back to sign in",
        "home_title": "Workbench",
        "home_h1": "Solvation workbench",
        "home_lead": "Choose a trajectory and the distance from the solute that defines the water occupancy zone.",
        "home_new": "New analysis",
        "home_upload_help": "GRO up to 512 KiB and XTC up to 6 MiB, with matching atom order. Up to 6,000 atoms, 1,000 frames, and 400 analysed frames. Residue-name selection accepts up to 300 atoms. SOL, WAT, TIP3 or HOH waters with oxygen OW, O or OH2.",
        "home_gap_help": "Brief exits can count as part of the same intermittent visit.",
        "home_submit": "Run analysis",
        "home_sample_h2": "Example trajectory",
        "home_sample_body": "900 water molecules surrounding a 14-atom solute. The example has 200 frames, spaced by 0.5 ps, using synthetic Langevin dynamics.",
        "home_retention": "The workstation processes one analysis at a time. Each account can submit up to eight per day. Files and results remain available only to your account for seven days.",
        "home_history_h2": "My analyses",
        "home_history_empty": "Your analyses will appear here after your first submission.",
        "source_demo_title": "Synthetic example",
        "source_upload_title": "Uploaded trajectory",
        "detail_title": "Result",
        "detail_back": "← Workbench",
        "detail_metrics_aria": "Analysis summary",
        "detail_mean_h2": "Mean occupancy",
        "detail_mean_sub_prefix": "molecules · standard error",
        "detail_se_unavailable": "unavailable",
        "detail_occupied_h2": "Occupied zone",
        "detail_occupied_sub": "of analysed frames",
        "detail_visit_h2": "Mean complete visit",
        "detail_visit_sub": "excludes visits truncated by the window",
        "detail_chart_h2": "Water in the zone",
        "detail_frames_unit": "frames",
        "detail_chart_sub": "Water molecules by trajectory time (ps)",
        "detail_canvas_aria": "Zone occupancy over time. Use the frame slider or download the CSV to inspect individual values.",
        "detail_inspect_label": "Inspect frame",
        "detail_noscript": "The CSV contains the full time series for inspection.",
        "detail_files_h2": "Analysis files",
        "detail_files_body_base": "The archive bundles the trajectory, project file, report, tables",
        "detail_files_body_density": ", OpenDX density map",
        "detail_files_body_end": ", and integrity manifest.",
        "detail_dl_zip": "Download ZIP archive",
        "detail_dl_csv": "Download CSV series",
        "detail_trust_summary": "SOZLab trust notes",
        "detail_trust_empty": "The engine recorded no caveats for this analysis.",
        "detail_failed_h2": "Analysis failed",
        "detail_back_bench": "Back to workbench",
        "detail_pending_body": "The AMAZONIA WORKS workstation is processing your trajectory. This page refreshes automatically.",
        "detail_refresh": "Refresh now",
        "status_done": "Completed",
        "status_queued": "Queued",
        "status_running": "Processing",
        "status_failed": "Failed",
        "form_source_label": "Trajectory",
        "form_source_demo": "SOZLab synthetic example",
        "form_source_upload": "My GROMACS files",
        "form_topology_label": "GRO topology",
        "form_trajectory_label": "XTC trajectory",
        "form_residue_label": "Solute residue name",
        "form_residue_invalid": "Use a residue name present in the topology.",
        "form_residue_missing": "Specify the residue that defines the centre of the zone.",
        "form_cutoff_label": "Zone radius (Å)",
        "form_stride_label": "Sampling stride",
        "form_stride_1": "Every frame",
        "form_stride_2": "Every 2 frames",
        "form_stride_4": "Every 4 frames",
        "form_stride_10": "Every 10 frames",
        "form_gap_label": "Permitted gap (ps)",
        "form_density_label": "Include 3D density map (OpenDX)",
        "form_file_error": "Choose a {suffix} file up to {max_kib} KiB.",
        "err_active_run": "Wait for your current analysis to finish before starting another.",
        "err_quota": "The pilot analysis limit has been reached. Please try again later.",
        "err_411": "Content-Length header is required.",
        "err_413": "Upload exceeds the pilot size limit.",
    },
}

RUN_ERROR_EN = {
    "Não foi possível ler ou analisar estes arquivos. Confira o par GRO/XTC, o resíduo e a caixa periódica.":
        "Could not read or analyse these files. Check the GRO/XTC pair, residue name, and periodic box.",
    "A análise excedeu dois minutos. Reduza a trajetória ou aumente o intervalo de amostragem.":
        "The analysis exceeded two minutes. Shorten the trajectory or increase the sampling stride.",
    "A estação interrompeu a análise duas vezes. Envie uma trajetória menor para tentar novamente.":
        "The workstation interrupted the analysis twice. Submit a smaller trajectory to try again.",
    "Falha ao processar a análise na estação. Tente novamente.":
        "Failed to process the analysis on the workstation. Please try again.",
    "O GRO deve conter de 1 a 6.000 átomos.":
        "The GRO file must contain between 1 and 6,000 atoms.",
    "O cabeçalho XTC deve corresponder à contagem de átomos do GRO.":
        "The XTC header must match the atom count of the GRO file.",
    "Use até 1.000 quadros e uma amostragem que analise de 2 a 400 quadros.":
        "Use up to 1,000 frames and a sampling stride that analyses between 2 and 400 frames.",
    "Escolha um resíduo de soluto que selecione de 1 a 300 átomos no GRO.":
        "Choose a solute residue that selects between 1 and 300 atoms in the GRO file.",
    "Cada água precisa de um oxigênio OW, O ou OH2 em SOL, WAT, TIP3 ou HOH.":
        "Each water molecule needs an OW, O or OH2 oxygen in SOL, WAT, TIP3 or HOH.",
    "Alguns resíduos de água não têm um oxigênio reconhecido.":
        "Some water residues do not contain a recognised oxygen atom.",
    "Os quadros precisam de coordenadas, tempo e caixa periódica válidos.":
        "Frames must contain valid coordinates, timestamps, and periodic box dimensions.",
    "Os tempos dos quadros analisados precisam crescer ao longo da trajetória.":
        "Timestamps of the analysed frames must increase monotonically along the trajectory.",
    "O mapa precisa de três átomos de soluto não colineares. Execute sem o mapa ou altere o resíduo.":
        "The density map requires three non-collinear solute atoms. Run without the map or choose another residue.",
    "A geometria não permite alinhar o mapa. Execute sem o mapa de densidade.":
        "The geometry does not permit aligning the map. Run without the density map.",
    "O resultado excedeu o limite do piloto. Aumente o intervalo de amostragem.":
        "The output exceeded the pilot size limit. Increase the sampling stride.",
    "O pacote excedeu 20 MiB. Reduza a trajetória ou aumente a amostragem.":
        "The archive exceeded 20 MiB. Shorten the trajectory or increase the sampling stride.",
}


def get_copy(lang):
    return COPY["en-GB"] if lang == "en-GB" else COPY["pt-BR"]


def translate_run_error(error_text, lang):
    if lang == "en-GB" and error_text in RUN_ERROR_EN:
        return RUN_ERROR_EN[error_text]
    return error_text


def format_run_params(params, lang):
    residue = params.get("residue", "")
    cutoff = params.get("cutoff", "")
    stride = params.get("stride", 1)
    gap = params.get("gap", 0)
    if lang == "en-GB":
        unit = "frame" if stride == 1 else "frames"
        return f"{residue} · {cutoff} Å radius · stride {stride} {unit} · {gap} ps permitted gap"
    unit = "quadro" if stride == 1 else "quadros"
    return f"{residue} · raio de {cutoff} Å · passo de {stride} {unit} · ausência tolerada de {gap} ps"


def i18n_context(request):
    lang = getattr(request, "aw_lang", None) or resolve_request_language(request)
    return {
        "aw_lang": lang,
        "i18n": get_copy(lang),
    }
