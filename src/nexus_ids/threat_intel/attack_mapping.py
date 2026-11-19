"""Transparent MITRE ATT&CK mapping layer.

Every technique ID, name and tactic below was checked against https://attack.mitre.org
(Enterprise matrix, site footer "ATT&CK content v20.1", checked 2026-11-20).

IMPORTANT - what a mapping means here
    A row maps a *dataset class / model output* to the ATT&CK technique that the documented attack
    tool most plausibly instantiates. It is a hypothesis to help an analyst triage, NOT proof that a
    technique was used: flow features carry no payload, so e.g. "WebAttack" cannot distinguish an
    SQL injection from a brute-forced login form. ``certainty`` records how strong the link is:
        high    - the dataset documentation names the tool/behaviour and it IS the technique
                  (e.g. Patator password guessing against SSH/FTP -> T1110.001)
        medium  - the technique is the most plausible reading but alternatives exist
        low     - heuristic; shown to the analyst with a warning
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

ATTACK_URL = "https://attack.mitre.org/techniques/{}/"


@dataclass(frozen=True)
class AttackMapping:
    dataset_label: str
    observed_behaviour: str
    technique_id: str
    technique_name: str
    tactic_id: str
    tactic: str
    certainty: str
    rationale: str

    @property
    def url(self) -> str:
        return ATTACK_URL.format(self.technique_id.replace(".", "/"))

    def to_dict(self) -> dict:
        return {**asdict(self), "reference": self.url}


_M = AttackMapping
CICIDS2017_MAPPINGS: dict[str, list[AttackMapping]] = {
    "PortScan": [
        _M("PortScan", "one source contacts many destination ports of a host in rapid succession, mostly short/RST flows",
           "T1046", "Network Service Discovery", "TA0007", "Discovery", "high",
           "CIC-IDS2017 documents nmap scans (sS, sT, sF, sX, ...) against the victim web server; enumerating listening services is T1046."),
        _M("PortScan", "scan originates from outside the victim network",
           "T1595.001", "Active Scanning: Scanning IP Blocks", "TA0043", "Reconnaissance", "low",
           "If the scanner is external and pre-compromise, the same traffic may be recorded as reconnaissance; flow data cannot tell intent."),
    ],
    "BruteForce": [
        _M("BruteForce", "many short repeated TCP sessions from one source to port 21/22 of one server",
           "T1110.001", "Brute Force: Password Guessing", "TA0006", "Credential Access", "high",
           "Dataset documentation: FTP-Patator and SSH-Patator password-guessing tools against the Ubuntu web server."),
    ],
    "DoS": [
        _M("DoS", "high-rate HTTP request floods (Hulk, GoldenEye) or slow, long-held partial HTTP connections (Slowloris, Slowhttptest)",
           "T1499.002", "Endpoint Denial of Service: Service Exhaustion Flood", "TA0040", "Impact", "high",
           "All four tools exhaust the web-server's HTTP service (connection/worker slots), which is the definition of T1499.002."),
    ],
    "DDoS": [
        _M("DDoS", "HTTP flood from three external hosts (NAT-ed through the firewall) to the web server",
           "T1499.002", "Endpoint Denial of Service: Service Exhaustion Flood", "TA0040", "Impact", "medium",
           "LOIC in HTTP mode targets the web service; T1498.001 (Direct Network Flood) is the alternative if volume, not the service, is exhausted."),
        _M("DDoS", "same traffic interpreted as volumetric flooding",
           "T1498.001", "Network Denial of Service: Direct Network Flood", "TA0040", "Impact", "low",
           "Alternative reading; flow features alone cannot tell which resource was exhausted."),
    ],
    "WebAttack": [
        _M("WebAttack", "HTTP sessions to the web server carrying SQL injection / XSS / login brute-force (DVWA)",
           "T1190", "Exploit Public-Facing Application", "TA0001", "Initial Access", "medium",
           "SQLi and XSS exploit the public-facing DVWA application; flows cannot separate the three sub-types, so the family is mapped."),
        _M("WebAttack", "repeated HTTP login attempts",
           "T1110.001", "Brute Force: Password Guessing", "TA0006", "Credential Access", "low",
           "The 'Web Attack - Brute Force' sub-type is password guessing against a web form."),
    ],
    "Botnet": [
        _M("Botnet", "periodic HTTP check-ins from several internal Windows hosts to one external server",
           "T1071.001", "Application Layer Protocol: Web Protocols", "TA0011", "Command and Control", "medium",
           "Dataset documentation: ARES botnet, an HTTP-based C2 framework; beaconing over HTTP matches T1071.001."),
    ],
    "Infiltration": [
        _M("Infiltration", "victim downloads a file from an external host (Dropbox / USB 'cool disk' scenario), then opens a session to the attacker",
           "T1204.002", "User Execution: Malicious File", "TA0002", "Execution", "low",
           "Documentation describes a malicious file executed by the victim; network flows only show the download / call-back, not execution."),
        _M("Infiltration", "compromised internal host scans other internal hosts (second step)",
           "T1046", "Network Service Discovery", "TA0007", "Discovery", "high",
           "Documented second stage: nmap port scan from the infected Vista host against all other clients."),
    ],
    "Heartbleed": [
        _M("Heartbleed", "long TLS session to port 444 with abnormal response volumes",
           "T1190", "Exploit Public-Facing Application", "TA0001", "Initial Access", "medium",
           "Heartbleed (CVE-2014-0160) exploits a public-facing OpenSSL service."),
        _M("Heartbleed", "memory disclosure may leak keys / credentials",
           "T1212", "Exploitation for Credential Access", "TA0006", "Credential Access", "low",
           "Only if leaked memory contained credentials - not observable in flow data."),
    ],
}

UNSW_NB15_MAPPINGS: dict[str, list[AttackMapping]] = {
    "Reconnaissance": [_M("Reconnaissance", "probing / scanning traffic", "T1046", "Network Service Discovery", "TA0007",
                          "Discovery", "medium", "UNSW-NB15 'Reconnaissance' covers scans and probes generated by IXIA PerfectStorm.")],
    "DoS": [_M("DoS", "resource exhaustion attempts", "T1499", "Endpoint Denial of Service", "TA0040", "Impact", "medium",
               "Generic DoS category; the exact sub-technique is not recoverable from the label.")],
    "Exploits": [_M("Exploits", "traffic exploiting known vulnerabilities", "T1190", "Exploit Public-Facing Application",
                    "TA0001", "Initial Access", "low", "Category mixes many CVE exploits; T1210 (Exploitation of Remote Services) is equally plausible.")],
    "Backdoor": [_M("Backdoor", "covert remote-access traffic", "T1071", "Application Layer Protocol", "TA0011",
                    "Command and Control", "low", "Backdoor traffic is C2 traffic; protocol not identified by the label.")],
}

TON_IOT_MAPPINGS: dict[str, list[AttackMapping]] = {
    "scanning": [_M("scanning", "port / host scanning", "T1046", "Network Service Discovery", "TA0007", "Discovery", "high", "TON_IoT 'scanning' class (nmap/nessus).")],
    "password": [_M("password", "password cracking against services", "T1110", "Brute Force", "TA0006", "Credential Access", "high", "TON_IoT 'password' class.")],
    "ddos": [_M("ddos", "distributed flooding", "T1498", "Network Denial of Service", "TA0040", "Impact", "medium", "TON_IoT 'ddos' class.")],
    "dos": [_M("dos", "flooding from one source", "T1499", "Endpoint Denial of Service", "TA0040", "Impact", "medium", "TON_IoT 'dos' class.")],
    "injection": [_M("injection", "injection payloads to web apps", "T1190", "Exploit Public-Facing Application", "TA0001", "Initial Access", "medium", "TON_IoT 'injection' class.")],
    "xss": [_M("xss", "cross-site scripting payloads", "T1190", "Exploit Public-Facing Application", "TA0001", "Initial Access", "medium", "TON_IoT 'xss' class.")],
    "backdoor": [_M("backdoor", "persistent remote access", "T1071", "Application Layer Protocol", "TA0011", "Command and Control", "low", "TON_IoT 'backdoor' class.")],
}

ALL_MAPPINGS = {"cicids2017": CICIDS2017_MAPPINGS, "unsw_nb15": UNSW_NB15_MAPPINGS, "ton_iot": TON_IOT_MAPPINGS}


def map_label(label: str, dataset: str = "cicids2017") -> list[dict]:
    return [m.to_dict() for m in ALL_MAPPINGS.get(dataset, {}).get(label, [])]


def mapping_table(dataset: str = "cicids2017") -> list[dict]:
    return [m.to_dict() for ms in ALL_MAPPINGS[dataset].values() for m in ms]


# kill-chain ordering of tactics, used by the correlation engine to judge "progression"
TACTIC_ORDER = ["TA0043", "TA0001", "TA0002", "TA0006", "TA0007", "TA0008", "TA0011", "TA0010", "TA0040"]
