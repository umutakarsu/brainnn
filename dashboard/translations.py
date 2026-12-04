"""
IC-LEM Dashboard — Multilingual Translation Module
====================================================
Strings for the dashboard in Turkish (TR), English (EN) and German (DE).

House rules for these strings: plain factual wording, no emoji, no em- or
en-dashes, no arrow glyphs. Anything that is a hand-set assumption rather
than an output of the simulation is labelled as such.
"""

T = {
    # ── Page header ──
    "page_title": {
        "tr": "IC-LEM simülasyon paneli",
        "en": "IC-LEM simulation dashboard",
        "de": "IC-LEM-Simulationsdashboard",
    },
    "page_subtitle": {
        "tr": (
            "In silico kapalı döngü duygu modülasyonu. \"Beyond the Pill\": üç ilaç koşulu ve "
            "bir kapalı döngü implant koşulu, aynı oyuncak devre modelinde."
        ),
        "en": (
            "In silico closed-loop emotional modulation. \"Beyond the Pill\": three drug "
            "conditions and one closed-loop implant condition in the same toy circuit model."
        ),
        "de": (
            "In-silico-Closed-Loop-Emotionsmodulation. \"Beyond the Pill\": drei "
            "Medikamentenbedingungen und eine Closed-Loop-Implantatbedingung im selben "
            "vereinfachten Schaltkreismodell."
        ),
    },

    # ── Scope note (always visible, near the top) ──
    "scope_note": {
        "tr": (
            "**Bu sayfa ne gösteriyor.** Ateşleme hızı eğrileri, 180 nöronluk küçük bir "
            "sızıntılı entegre-et-ateşle ağından gelir (BLA, mPFC, NAc; sabit tohum). İlaç ve "
            "stimülasyon parametreleri elle belirlenmiştir, veriye uydurulmamıştır. Etki "
            "başlangıç süreleri, uzamsal seçicilik yüzdeleri, karşılaştırma tablosu ve özet "
            "skorlar elle girilmiş örnek değerlerdir; ölçüm ya da simülasyon çıktısı değildir. "
            "Kapalı döngü koşulunda stimülasyon, BLA'ya doğrudan uygulanan elle ayarlanmış bir "
            "hiperpolarize edici akım da içerir; bu yüzden BLA aktivitesindeki düşüşün bir "
            "kısmı modelden kendiliğinden çıkmaz, modele önceden konmuştur. Buradaki hiçbir "
            "şey klinik kanıt değildir."
        ),
        "en": (
            "**What this page shows.** The firing-rate traces come from a small leaky "
            "integrate-and-fire network of 180 neurons (BLA, mPFC, NAc; fixed seed). The drug "
            "and stimulation parameters are set by hand, not fitted to data. Onset times, "
            "spatial selectivity percentages, the comparison table and the summary scores are "
            "illustrative values entered by hand; they are not measurements and not outputs "
            "of the simulation. In the closed-loop condition the stimulation also includes a "
            "hand-set hyperpolarising current applied directly to BLA, so part of the drop in "
            "BLA activity is built into the model rather than emerging from it. Nothing here "
            "is clinical evidence."
        ),
        "de": (
            "**Was diese Seite zeigt.** Die Feuerratenkurven stammen aus einem kleinen "
            "Leaky-Integrate-and-Fire-Netzwerk mit 180 Neuronen (BLA, mPFC, NAc; fester "
            "Seed). Die Medikamenten- und Stimulationsparameter sind von Hand gesetzt und "
            "nicht an Daten angepasst. Wirkungseintritt, räumliche Selektivität in Prozent, "
            "die Vergleichstabelle und die Gesamtbewertungen sind von Hand eingetragene "
            "Beispielwerte; sie sind weder Messungen noch Ergebnisse der Simulation. In der "
            "Closed-Loop-Bedingung enthält die Stimulation zusätzlich einen von Hand "
            "gesetzten hyperpolarisierenden Strom direkt auf die BLA. Ein Teil des Rückgangs "
            "der BLA-Aktivität ist also in das Modell eingebaut und ergibt sich nicht aus "
            "ihm. Nichts auf dieser Seite ist klinische Evidenz."
        ),
    },

    # ── Sidebar ──
    "sidebar_title": {
        "tr": "Koşul",
        "en": "Condition",
        "de": "Bedingung",
    },
    "mode_label": {
        "tr": "Müdahale",
        "en": "Intervention",
        "de": "Intervention",
    },
    "running_spinner": {
        "tr": "Simülasyon çalışıyor...",
        "en": "Running simulation...",
        "de": "Simulation läuft...",
    },

    # ── Treatment labels ──
    "label_ssri": {
        "tr": "SSRI (fluoksetin)",
        "en": "SSRI (fluoxetine)",
        "de": "SSRI (Fluoxetin)",
    },
    "label_benzo": {
        "tr": "Benzodiazepin (alprazolam)",
        "en": "Benzodiazepine (alprazolam)",
        "de": "Benzodiazepin (Alprazolam)",
    },
    "label_ketamine": {
        "tr": "Ketamin (esketamin)",
        "en": "Ketamine (esketamine)",
        "de": "Ketamin (Esketamin)",
    },
    "label_iclem": {
        "tr": "Kapalı döngü implant (IC-LEM)",
        "en": "Closed-loop implant (IC-LEM)",
        "de": "Closed-Loop-Implantat (IC-LEM)",
    },
    "short_ssri": {"tr": "SSRI", "en": "SSRI", "de": "SSRI"},
    "short_benzo": {"tr": "Benzodiazepin", "en": "Benzodiazepine", "de": "Benzodiazepin"},
    "short_ketamine": {"tr": "Ketamin", "en": "Ketamine", "de": "Ketamin"},
    "short_iclem": {"tr": "IC-LEM", "en": "IC-LEM", "de": "IC-LEM"},

    # ── Condition descriptions (short) ──
    "desc_ssri": {
        "tr": (
            "En yaygın antidepresan sınıfı. Serotonin düzeyini artırır; klinik etkisi "
            "haftalar içinde ortaya çıkar ve tek bir devreyle sınırlı kalmaz."
        ),
        "en": (
            "The most widely prescribed class of antidepressant. It raises serotonin levels; "
            "the clinical effect takes weeks to appear and is not limited to one circuit."
        ),
        "de": (
            "Die am häufigsten verordnete Klasse von Antidepressiva. Sie erhöht den "
            "Serotoninspiegel; die klinische Wirkung tritt erst nach Wochen ein und ist "
            "nicht auf einen Schaltkreis beschränkt."
        ),
    },
    "desc_benzo": {
        "tr": (
            "Anksiyete ve panik atakta kullanılan sakinleştirici. Hızlı etki eder; bağımlılık "
            "riski yüksektir ve bilişsel işlemeyi yavaşlatır."
        ),
        "en": (
            "A sedative used for anxiety and panic attacks. It acts quickly, carries a high "
            "risk of dependence and slows cognitive processing."
        ),
        "de": (
            "Ein Beruhigungsmittel gegen Angst und Panikattacken. Es wirkt schnell, birgt "
            "ein hohes Abhängigkeitsrisiko und verlangsamt die kognitive Verarbeitung."
        ),
    },
    "desc_ketamine": {
        "tr": (
            "Hızlı etkili bir antidepresan. Saatler içinde sinaptik bağlantıları güçlendirir; "
            "etkisi geçicidir ve dozun tekrarlanması gerekir."
        ),
        "en": (
            "A fast-acting antidepressant. It strengthens synaptic connections within hours; "
            "the effect is temporary and doses have to be repeated."
        ),
        "de": (
            "Ein schnell wirkendes Antidepressivum. Es stärkt synaptische Verbindungen "
            "innerhalb von Stunden; die Wirkung ist vorübergehend und die Gabe muss "
            "wiederholt werden."
        ),
    },
    "desc_iclem": {
        "tr": (
            "Varsayımsal bir implant. Modelde BLA ateşleme hızını izler ve hız eşiği "
            "aştığında mPFC'yi uyarır. Burada gösterilen, bu fikrin modeldeki karşılığıdır; "
            "gerçek bir cihazın sonucu değildir."
        ),
        "en": (
            "A hypothetical implant. In the model it monitors the BLA firing rate and "
            "stimulates mPFC when the rate crosses a threshold. What is shown is that idea as "
            "implemented in the model, not the result of a real device."
        ),
        "de": (
            "Ein hypothetisches Implantat. Im Modell überwacht es die BLA-Feuerungsrate und "
            "stimuliert den mPFC, sobald die Rate eine Schwelle überschreitet. Gezeigt wird "
            "diese Idee in der Umsetzung des Modells, nicht das Ergebnis eines realen Geräts."
        ),
    },

    # ── Top metrics ──
    "metrics_title": {
        "tr": "Bu çalıştırmanın özeti",
        "en": "Summary of this run",
        "de": "Zusammenfassung dieses Laufs",
    },
    "metric_bla_reduction": {
        "tr": "BLA aktivite azalması",
        "en": "BLA activity reduction",
        "de": "BLA-Aktivitätsreduktion",
    },
    "metric_stim_ratio": {
        "tr": "Stimülasyonun açık kaldığı süre",
        "en": "Stimulation duty cycle",
        "de": "Stimulations-Einschaltdauer",
    },
    "metric_nac_blunting": {
        "tr": "NAc aktivite azalması",
        "en": "NAc activity reduction",
        "de": "NAc-Aktivitätsreduktion",
    },
    "metric_onset": {
        "tr": "Etki başlangıcı (varsayım)",
        "en": "Onset latency (assumed)",
        "de": "Wirkungseintritt (Annahme)",
    },
    "metric_precision": {
        "tr": "Uzamsal seçicilik (varsayım)",
        "en": "Spatial selectivity (assumed)",
        "de": "Räumliche Selektivität (Annahme)",
    },
    "metric_note": {
        "tr": (
            "Aktivite azalması, bu çalıştırmada düzleştirilmiş ortalama ateşleme hızının ilk "
            "400 ms ile son 400 ms arasındaki değişimidir; negatif değer artış demektir. "
            "Etkisi t = 0 civarında başlayan koşullarda (benzodiazepin, ketamin) ilk pencere "
            "zaten etki altındadır, bu yüzden değer etkiyi olduğundan küçük gösterir. Etki "
            "başlangıcı ve uzamsal seçicilik elle girilmiş varsayımlardır, simülasyon çıktısı "
            "değildir."
        ),
        "en": (
            "Activity reduction is the change in mean smoothed firing rate between the first "
            "400 ms and the last 400 ms of this run; a negative value is an increase. For "
            "conditions whose effect starts near t = 0 (benzodiazepine, ketamine) the first "
            "window is already under the effect, so the figure understates it. Onset latency "
            "and spatial selectivity are assumptions entered by hand, not outputs of the "
            "simulation."
        ),
        "de": (
            "Die Aktivitätsreduktion ist die Änderung der mittleren geglätteten Feuerungsrate "
            "zwischen den ersten 400 ms und den letzten 400 ms dieses Laufs; ein negativer "
            "Wert bedeutet einen Anstieg. Bei Bedingungen, deren Wirkung nahe t = 0 einsetzt "
            "(Benzodiazepin, Ketamin), steht schon das erste Fenster unter der Wirkung, der "
            "Wert unterschätzt sie daher. Wirkungseintritt und räumliche Selektivität sind "
            "von Hand eingetragene Annahmen, keine Ergebnisse der Simulation."
        ),
    },

    # ── Onset latency values ──
    "onset_ssri": {"tr": "2-4 hafta", "en": "2-4 weeks", "de": "2-4 Wochen"},
    "onset_benzo": {"tr": "< 30 dk", "en": "< 30 min", "de": "< 30 Min."},
    "onset_ketamine": {"tr": "< 2 saat", "en": "< 2 hours", "de": "< 2 Stunden"},
    "onset_iclem": {"tr": "< 100 ms", "en": "< 100 ms", "de": "< 100 ms"},

    # ── Tabs ──
    "tab_neural": {
        "tr": "Nöral aktivite",
        "en": "Neural activity",
        "de": "Neuronale Aktivität",
    },
    "tab_efield": {
        "tr": "Elektrik alan",
        "en": "Electric field",
        "de": "Elektrisches Feld",
    },
    "tab_comparison": {
        "tr": "Karşılaştırma tablosu",
        "en": "Comparison table",
        "de": "Vergleichstabelle",
    },
    "tab_analysis": {
        "tr": "Model notları",
        "en": "Model notes",
        "de": "Modellnotizen",
    },

    # ── Neural Activity plots ──
    "neural_title": {
        "tr": "Devre aktivitesi",
        "en": "Circuit activity",
        "de": "Schaltkreisaktivität",
    },
    "neural_caption": {
        "tr": (
            "Tek bir tohumlu çalıştırma, 2000 ms. Üstte spike raster (BLA nöronları 0-99, "
            "mPFC nöronları 100-149), ortada 50 ms ile düzleştirilmiş BLA ateşleme hızı, "
            "altta ilaç koşullarında NAc ateşleme hızı, implant koşulunda stimülasyonun açık "
            "olduğu anlar."
        ),
        "en": (
            "One seeded run, 2000 ms. Top: spike raster (BLA neurons 0-99, mPFC neurons "
            "100-149). Middle: BLA firing rate smoothed over 50 ms. Bottom: NAc firing rate "
            "for the drug conditions, or the times stimulation was on for the implant "
            "condition."
        ),
        "de": (
            "Ein Lauf mit festem Seed, 2000 ms. Oben: Spike-Raster (BLA-Neuronen 0-99, "
            "mPFC-Neuronen 100-149). Mitte: BLA-Feuerungsrate, über 50 ms geglättet. Unten: "
            "NAc-Feuerungsrate bei den Medikamentenbedingungen bzw. die Zeiten mit aktiver "
            "Stimulation bei der Implantatbedingung."
        ),
    },
    "plot_raster_title": {
        "tr": "Spike raster: BLA ve mPFC",
        "en": "Spike raster: BLA and mPFC",
        "de": "Spike-Raster: BLA und mPFC",
    },
    "plot_bla_rate_title": {
        "tr": "BLA ateşleme hızı (Hz)",
        "en": "BLA firing rate (Hz)",
        "de": "BLA-Feuerungsrate (Hz)",
    },
    "plot_nac_title": {
        "tr": "Nucleus accumbens (ödül devresi) ateşleme hızı",
        "en": "Nucleus accumbens (reward circuit) firing rate",
        "de": "Feuerungsrate des Nucleus accumbens (Belohnungsschaltkreis)",
    },
    "plot_stim_title": {
        "tr": "Stimülasyon zamanlaması",
        "en": "Stimulation timing",
        "de": "Zeitverlauf der Stimulation",
    },
    "legend_bla_spikes": {
        "tr": "BLA spike'ları", "en": "BLA spikes", "de": "BLA-Spikes",
    },
    "legend_mpfc_spikes": {
        "tr": "mPFC spike'ları", "en": "mPFC spikes", "de": "mPFC-Spikes",
    },
    "legend_cl_on": {
        "tr": "Kapalı döngü açık", "en": "Closed loop on", "de": "Closed Loop ein",
    },
    "legend_bla_rate": {
        "tr": "BLA ateşleme hızı", "en": "BLA firing rate", "de": "BLA-Feuerungsrate",
    },
    "legend_threshold": {
        "tr": "Eşik", "en": "Threshold", "de": "Schwelle",
    },
    "legend_stim_active": {
        "tr": "Stimülasyon açık", "en": "Stimulation on", "de": "Stimulation aktiv",
    },
    "legend_nac_rate": {
        "tr": "NAc ateşleme hızı", "en": "NAc firing rate", "de": "NAc-Feuerungsrate",
    },
    "legend_stim_onoff": {
        "tr": "Stimülasyon (açık = 1)", "en": "Stimulation (on = 1)",
        "de": "Stimulation (ein = 1)",
    },
    "axis_neuron": {
        "tr": "Nöron no.", "en": "Neuron index", "de": "Neuron Nr.",
    },
    "axis_hz": {"tr": "Hz", "en": "Hz", "de": "Hz"},
    "axis_onoff": {"tr": "Açık / kapalı", "en": "On / off", "de": "Ein / aus"},
    "axis_time": {"tr": "Zaman (ms)", "en": "Time (ms)", "de": "Zeit (ms)"},

    # ── E-field tab ──
    "efield_title": {
        "tr": "Elektrot potansiyeli: tek monopolar elektrot ve dört elektrotlu dizi",
        "en": "Electrode potential: single monopolar electrode and four-electrode array",
        "de": "Elektrodenpotential: einzelne monopolare Elektrode und Vier-Elektroden-Array",
    },
    "efield_caption": {
        "tr": (
            "Homojen bir ortamda (iletkenlik 0,3) nokta kaynakların statik potansiyeli; "
            "dizide her elektrota sabit bir faz çarpanı uygulanır. Bu şematik bir hesaptır, "
            "doku modeli ya da alan çözücü değildir ve yukarıdaki devre simülasyonuna bağlı "
            "değildir. Dört elektrot hedefe eşit uzaklıkta olduğu için faz çarpanları "
            "aynıdır; bu hesap dizinin hedefe odaklandığını göstermez."
        ),
        "en": (
            "Static potential of point sources in a homogeneous medium (conductivity 0.3); "
            "the array applies a fixed phase factor to each electrode. This is a schematic "
            "calculation, not a tissue model or a field solver, and it is not coupled to the "
            "circuit simulation above. Because the four electrodes are equidistant from the "
            "target their phase factors are identical, so this calculation does not show the "
            "array focusing on the target."
        ),
        "de": (
            "Statisches Potential von Punktquellen in einem homogenen Medium (Leitfähigkeit "
            "0,3); im Array erhält jede Elektrode einen festen Phasenfaktor. Dies ist eine "
            "schematische Rechnung, kein Gewebemodell und kein Feldlöser, und sie ist nicht "
            "an die Schaltkreissimulation oben gekoppelt. Da die vier Elektroden gleich weit "
            "vom Ziel entfernt sind, sind ihre Phasenfaktoren identisch; die Rechnung zeigt "
            "also keine Fokussierung des Arrays auf das Ziel."
        ),
    },
    "efield_mono_title": {
        "tr": "Tek monopolar elektrot",
        "en": "Single monopolar electrode",
        "de": "Einzelne monopolare Elektrode",
    },
    "efield_phased_title": {
        "tr": "Dört elektrotlu dizi",
        "en": "Four-electrode array",
        "de": "Vier-Elektroden-Array",
    },
    "efield_colorbar": {
        "tr": "Potansiyel (k.b.)",
        "en": "Potential (a.u.)",
        "de": "Potential (w.E.)",
    },
    "efield_profile_title": {
        "tr": "y = 0 kesitinde normalize potansiyel",
        "en": "Normalised potential along the y = 0 cross-section",
        "de": "Normiertes Potential entlang des Querschnitts y = 0",
    },
    "efield_profile_caption": {
        "tr": "Her eğri, kesit üzerindeki kendi en büyük değerine bölünmüştür.",
        "en": "Each curve is divided by its own maximum along the cross-section.",
        "de": "Jede Kurve ist durch ihr eigenes Maximum entlang des Querschnitts geteilt.",
    },
    "efield_legend_electrodes": {
        "tr": "Elektrotlar", "en": "Electrodes", "de": "Elektroden",
    },
    "efield_legend_target": {
        "tr": "Hedef (BLA)", "en": "Target (BLA)", "de": "Ziel (BLA)",
    },
    "efield_legend_mono": {
        "tr": "Monopolar", "en": "Monopolar", "de": "Monopolar",
    },
    "efield_legend_phased": {
        "tr": "Dört elektrotlu dizi", "en": "Four-electrode array", "de": "Vier-Elektroden-Array",
    },
    "efield_legend_target_line": {
        "tr": "Hedef", "en": "Target", "de": "Ziel",
    },
    "efield_axis_norm": {
        "tr": "Normalize potansiyel",
        "en": "Normalised potential",
        "de": "Normiertes Potential",
    },

    # ── Comparison table ──
    "comp_title": {
        "tr": "Karşılaştırma tablosu",
        "en": "Comparison table",
        "de": "Vergleichstabelle",
    },
    "comp_subtitle": {
        "tr": (
            "Tablodaki değerler elle girilmiş, örnek amaçlı nitelemelerdir; simülasyon "
            "çıktısı ya da literatürden alınmış ölçümler değildir. Tek istisna IC-LEM "
            "sütunundaki BLA satırıdır: o değer bu sayfadaki implant çalıştırmasından gelir. "
            "IC-LEM sütunundaki diğer girdiler tasarım varsayımlarıdır."
        ),
        "en": (
            "The entries are hand-set, illustrative descriptors; they are not outputs of the "
            "simulation and not measurements taken from the literature. The one exception is "
            "the BLA row of the IC-LEM column, which comes from the implant run on this page. "
            "The other IC-LEM entries are design assumptions."
        ),
        "de": (
            "Die Einträge sind von Hand gesetzte, beispielhafte Einstufungen; sie sind weder "
            "Ergebnisse der Simulation noch Messwerte aus der Literatur. Einzige Ausnahme ist "
            "die BLA-Zeile der IC-LEM-Spalte: Dieser Wert stammt aus dem Implantatlauf auf "
            "dieser Seite. Die übrigen IC-LEM-Einträge sind Entwurfsannahmen."
        ),
    },
    "comp_numerical": {
        "tr": "Elle verilmiş özet skor",
        "en": "Hand-set summary score",
        "de": "Von Hand vergebene Gesamtbewertung",
    },
    "comp_numerical_caption": {
        "tr": (
            "Bu skorlar yazar tarafından elle verilmiştir. Arkalarında bir formül yoktur ve "
            "simülasyondan türetilmemiştir; bir sonuç olarak okunmamalıdır."
        ),
        "en": (
            "These scores were assigned by hand by the author. There is no formula behind "
            "them and they are not derived from the simulation; do not read them as a result."
        ),
        "de": (
            "Diese Bewertungen hat der Autor von Hand vergeben. Ihnen liegt keine Formel "
            "zugrunde und sie sind nicht aus der Simulation abgeleitet; sie sind nicht als "
            "Ergebnis zu lesen."
        ),
    },
    "comp_score": {
        "tr": "Skor (0-100, elle verilmiş)",
        "en": "Score (0-100, hand-set)",
        "de": "Bewertung (0-100, von Hand)",
    },
    "tbl_this_run": {
        "tr": "bu çalıştırma", "en": "this run", "de": "dieser Lauf",
    },

    # ── Table row labels ──
    "tbl_param": {"tr": "Parametre", "en": "Parameter", "de": "Parameter"},
    "tbl_onset": {"tr": "Etki başlangıcı", "en": "Onset latency", "de": "Wirkungseintritt"},
    "tbl_spatial": {
        "tr": "Uzamsal seçicilik", "en": "Spatial selectivity", "de": "Räumliche Selektivität",
    },
    "tbl_bla_ctrl": {
        "tr": "BLA aktivite kontrolü", "en": "BLA activity control", "de": "BLA-Aktivitätskontrolle",
    },
    "tbl_blunting": {
        "tr": "Duygusal küntleşme riski",
        "en": "Emotional blunting risk",
        "de": "Risiko emotionaler Abstumpfung",
    },
    "tbl_cognitive": {
        "tr": "Bilişsel yan etki",
        "en": "Cognitive side effects",
        "de": "Kognitive Nebenwirkungen",
    },
    "tbl_addiction": {
        "tr": "Bağımlılık riski", "en": "Dependence risk", "de": "Abhängigkeitsrisiko",
    },
    "tbl_targeting": {
        "tr": "Hedefleme yöntemi", "en": "Targeting method", "de": "Zielverfahren",
    },
    "tbl_dosing": {
        "tr": "Doz ayarlanabilirliği", "en": "Dose titratability", "de": "Dosistitrierbarkeit",
    },
    "tbl_reversibility": {
        "tr": "Geri dönüşümlülük", "en": "Reversibility", "de": "Reversibilität",
    },
    "tbl_longterm": {
        "tr": "Uzun vadeli etkinlik", "en": "Long-term efficacy", "de": "Langzeitwirksamkeit",
    },

    # ── Table SSRI column ──
    "ssri_onset": {"tr": "2-4 hafta", "en": "2-4 weeks", "de": "2-4 Wochen"},
    "ssri_spatial": {
        "tr": "~%10 (tüm beyin)", "en": "~10% (whole brain)", "de": "~10 % (gesamtes Gehirn)",
    },
    "ssri_bla": {
        "tr": "Orta (%30-50 azalma)", "en": "Moderate (30-50% reduction)",
        "de": "Mäßig (30-50 % Reduktion)",
    },
    "ssri_blunting": {"tr": "Yüksek", "en": "High", "de": "Hoch"},
    "ssri_cognitive": {
        "tr": "Orta (bilişsel bulanıklık)", "en": "Moderate (brain fog)",
        "de": "Mäßig (Benommenheit)",
    },
    "ssri_addiction": {"tr": "Düşük", "en": "Low", "de": "Niedrig"},
    "ssri_targeting": {"tr": "Sistemik (oral)", "en": "Systemic (oral)", "de": "Systemisch (oral)"},
    "ssri_dosing": {
        "tr": "Kaba (mg düzeyinde)", "en": "Coarse (mg scale)", "de": "Grob (mg-Skala)",
    },
    "ssri_reversibility": {
        "tr": "Haftalar sürer", "en": "Weeks to wash out", "de": "Wochen bis zur Auswaschung",
    },
    "ssri_longterm": {"tr": "Orta", "en": "Moderate", "de": "Mäßig"},

    # ── Table Benzo column ──
    "benzo_onset": {"tr": "< 30 dakika", "en": "< 30 minutes", "de": "< 30 Minuten"},
    "benzo_spatial": {
        "tr": "~%5 (tüm beyin)", "en": "~5% (whole brain)", "de": "~5 % (gesamtes Gehirn)",
    },
    "benzo_bla": {
        "tr": "Yüksek (%60-80 azalma)", "en": "High (60-80% reduction)",
        "de": "Hoch (60-80 % Reduktion)",
    },
    "benzo_blunting": {"tr": "Orta", "en": "Moderate", "de": "Mäßig"},
    "benzo_cognitive": {
        "tr": "Yüksek (sedasyon, bellek bozulması)", "en": "High (sedation, memory impairment)",
        "de": "Hoch (Sedierung, Gedächtnisstörung)",
    },
    "benzo_addiction": {"tr": "Çok yüksek", "en": "Very high", "de": "Sehr hoch"},
    "benzo_targeting": {
        "tr": "Sistemik (oral/IV)", "en": "Systemic (oral/IV)", "de": "Systemisch (oral/i.v.)",
    },
    "benzo_dosing": {
        "tr": "Kaba (mg düzeyinde)", "en": "Coarse (mg scale)", "de": "Grob (mg-Skala)",
    },
    "benzo_reversibility": {
        "tr": "Rebound anksiyete", "en": "Rebound anxiety", "de": "Rebound-Angst",
    },
    "benzo_longterm": {
        "tr": "Düşük (tolerans)", "en": "Low (tolerance)", "de": "Niedrig (Toleranz)",
    },

    # ── Table Ketamine column ──
    "ket_onset": {"tr": "< 2 saat", "en": "< 2 hours", "de": "< 2 Stunden"},
    "ket_spatial": {
        "tr": "~%45 (devreye uyarlanır)", "en": "~45% (circuit-adaptive)",
        "de": "~45 % (schaltkreisadaptiv)",
    },
    "ket_bla": {
        "tr": "Yüksek (%50-70 azalma)", "en": "High (50-70% reduction)",
        "de": "Hoch (50-70 % Reduktion)",
    },
    "ket_blunting": {"tr": "Düşük", "en": "Low", "de": "Niedrig"},
    "ket_cognitive": {
        "tr": "Orta (geçici disosiyasyon)", "en": "Moderate (transient dissociation)",
        "de": "Mäßig (vorübergehende Dissoziation)",
    },
    "ket_addiction": {"tr": "Orta", "en": "Moderate", "de": "Mäßig"},
    "ket_targeting": {
        "tr": "IV / burun spreyi", "en": "IV / nasal spray", "de": "i.v. / Nasenspray",
    },
    "ket_dosing": {"tr": "Orta (mg/kg)", "en": "Moderate (mg/kg)", "de": "Mittel (mg/kg)"},
    "ket_reversibility": {
        "tr": "Etki geçici (günler)", "en": "Effect transient (days)",
        "de": "Wirkung vorübergehend (Tage)",
    },
    "ket_longterm": {
        "tr": "Orta (tekrar doz gerekli)", "en": "Moderate (repeat dosing required)",
        "de": "Mäßig (Wiederholungsdosen erforderlich)",
    },

    # ── Table IC-LEM column (design assumptions, see comp_subtitle) ──
    "iclem_onset": {
        "tr": "< 100 ms (tasarım hedefi)", "en": "< 100 ms (design target)",
        "de": "< 100 ms (Entwurfsziel)",
    },
    "iclem_spatial": {
        "tr": "%98 (tasarım varsayımı)", "en": "98% (design assumption)",
        "de": "98 % (Entwurfsannahme)",
    },
    "iclem_blunting": {
        "tr": "Yok varsayılmıştır", "en": "Assumed none", "de": "Als nicht vorhanden angenommen",
    },
    "iclem_cognitive": {
        "tr": "Yok varsayılmıştır", "en": "Assumed none", "de": "Als nicht vorhanden angenommen",
    },
    "iclem_addiction": {
        "tr": "Yok varsayılmıştır", "en": "Assumed none", "de": "Als nicht vorhanden angenommen",
    },
    "iclem_targeting": {
        "tr": "Elektrot dizisi (odaklı olduğu varsayılır)", "en": "Electrode array (assumed focal)",
        "de": "Elektrodenarray (als fokal angenommen)",
    },
    "iclem_dosing": {
        "tr": "Akım gerçek zamanlı ayarlanır",
        "en": "Current adjusted in real time",
        "de": "Strom wird in Echtzeit angepasst",
    },
    "iclem_reversibility": {
        "tr": "Anında (kapatılabilir)", "en": "Immediate (can be switched off)",
        "de": "Sofort (abschaltbar)",
    },
    "iclem_longterm": {
        "tr": "Bilinmiyor (modellenmedi)", "en": "Unknown (not modelled)",
        "de": "Unbekannt (nicht modelliert)",
    },

    # ── Model notes tab ──
    "analysis_title": {
        "tr": "Bu koşul modelde nasıl temsil ediliyor",
        "en": "How this condition is represented in the model",
        "de": "Wie diese Bedingung im Modell abgebildet ist",
    },
    "analysis_drug_detail_title": {
        "tr": "Mekanizma ve modeldeki karşılığı",
        "en": "Mechanism and its counterpart in the model",
        "de": "Mechanismus und seine Entsprechung im Modell",
    },
    "analysis_iclem_rec": {
        "tr": "Aynı modelde kapalı döngü koşulu",
        "en": "The closed-loop condition in the same model",
        "de": "Die Closed-Loop-Bedingung im selben Modell",
    },

    # ── Model notes per condition ──
    "analysis_ssri": {
        "tr": (
            "**Modelde.** SSRI koşulu farmakolojik bir model değil, elle belirlenmiş bir "
            "parametre kümesidir: ağ genelinde sinaptik kazanç +%10, BLA giriş akımı -%15 ve "
            "BLA ile NAc dinamiklerini sönümleyen 0,40'lık bir küntleşme terimi. Etki, 800 "
            "ms'de ortalanmış bir sigmoid boyunca devreye girer; bu, haftalar süren klinik "
            "başlangıcı temsil eder ve zaman ekseni ölçekli değildir.\n\n"
            "**Çalıştırmadan ne okunur.** Küntleşme terimi BLA'nın yanında NAc'ye de etki "
            "ettiği için NAc aktivitesi BLA ile birlikte düşer. Bu, tek bir devreye özgü "
            "olmayan bir ilacın modeldeki temsilidir.\n\n"
            "**Sınırlar.** NAc'deki düşüşün büyüklüğü doğrudan seçilen küntleşme değerinden "
            "gelir. Duygusal küntleşme fikrini örnekler; hastalarda ne sıklıkta ya da ne "
            "ölçüde görüldüğünü tahmin etmez."
        ),
        "en": (
            "**In the model.** The SSRI condition is a set of hand-set parameters, not a "
            "pharmacological model: network-wide synaptic gain +10%, BLA input drive -15%, "
            "and a blunting term of 0.40 that damps BLA and NAc dynamics. The effect ramps in "
            "along a sigmoid centred at 800 ms, which stands in for the weeks of clinical "
            "onset; the time axis is not to scale.\n\n"
            "**What to read from the run.** Because the blunting term acts on NAc as well as "
            "on BLA, NAc activity falls together with BLA activity. That is the model's "
            "representation of a drug that is not specific to one circuit.\n\n"
            "**Limits.** The size of the NAc drop follows directly from the chosen blunting "
            "value. It illustrates the idea of emotional blunting; it does not estimate how "
            "often or how strongly it occurs in patients."
        ),
        "de": (
            "**Im Modell.** Die SSRI-Bedingung ist ein Satz von Hand gesetzter Parameter, "
            "kein pharmakologisches Modell: netzwerkweite synaptische Verstärkung +10 %, "
            "BLA-Eingangsstrom -15 % und ein Abstumpfungsterm von 0,40, der die Dynamik von "
            "BLA und NAc dämpft. Die Wirkung setzt entlang einer bei 800 ms zentrierten "
            "Sigmoidkurve ein; sie steht für den klinischen Wirkungseintritt nach Wochen, "
            "die Zeitachse ist nicht maßstabsgetreu.\n\n"
            "**Was sich aus dem Lauf ablesen lässt.** Da der Abstumpfungsterm neben der BLA "
            "auch auf den NAc wirkt, sinkt die NAc-Aktivität zusammen mit der BLA-Aktivität. "
            "So bildet das Modell ein Medikament ab, das nicht auf einen Schaltkreis "
            "beschränkt ist.\n\n"
            "**Grenzen.** Die Größe des NAc-Rückgangs folgt direkt aus dem gewählten "
            "Abstumpfungswert. Er veranschaulicht die Idee der emotionalen Abstumpfung; er "
            "schätzt nicht, wie häufig oder wie stark sie bei Patienten auftritt."
        ),
    },
    "analysis_benzo": {
        "tr": (
            "**Modelde.** mPFC'den BLA'ya giden inhibisyon %50 güçlendirilir, BLA giriş "
            "akımı %60 azaltılır ve 0,20'lik bir küntleşme terimi uygulanır. Etki, "
            "çalıştırmanın en başında gecikmesiz başlar.\n\n"
            "**Çalıştırmadan ne okunur.** BLA ateşleme hızı çalıştırmanın başından itibaren "
            "düşüktür. Bu yüzden ilk 400 ms ile son 400 ms'yi karşılaştıran azalma ölçüsü "
            "küçük çıkar: başlangıç penceresi zaten ilacın etkisi altındadır. Hız eğrisinin "
            "kendisine bakmak daha bilgilendiricidir.\n\n"
            "**Sınırlar.** Sedasyon, bellek etkileri, tolerans ve bağımlılık "
            "benzodiazepinlerde bilinen klinik sorunlardır, ancak hiçbiri burada simüle "
            "edilmez. Karşılaştırma tablosunda elle girilmiş nitelemeler olarak yer alırlar."
        ),
        "en": (
            "**In the model.** Inhibition from mPFC onto BLA is strengthened by 50%, BLA "
            "input drive is reduced by 60%, and a blunting term of 0.20 is applied. The "
            "effect starts at the very beginning of the run, with no delay.\n\n"
            "**What to read from the run.** The BLA firing rate is low from the start of the "
            "run. The reduction metric, which compares the first 400 ms with the last 400 ms, "
            "is therefore small: the baseline window is already under the drug. The rate "
            "trace itself is the more informative view.\n\n"
            "**Limits.** Sedation, memory effects, tolerance and dependence are known "
            "clinical concerns with benzodiazepines, but none of them is simulated here. They "
            "appear in the comparison table as hand-set descriptors."
        ),
        "de": (
            "**Im Modell.** Die Hemmung vom mPFC auf die BLA wird um 50 % verstärkt, der "
            "BLA-Eingangsstrom um 60 % verringert und ein Abstumpfungsterm von 0,20 "
            "angewendet. Die Wirkung beginnt ohne Verzögerung gleich am Anfang des Laufs.\n\n"
            "**Was sich aus dem Lauf ablesen lässt.** Die BLA-Feuerungsrate ist von Beginn "
            "des Laufs an niedrig. Die Reduktionskennzahl, die die ersten 400 ms mit den "
            "letzten 400 ms vergleicht, fällt deshalb klein aus: Das Ausgangsfenster steht "
            "bereits unter der Wirkung. Die Ratenkurve selbst ist aufschlussreicher.\n\n"
            "**Grenzen.** Sedierung, Gedächtniseffekte, Toleranz und Abhängigkeit sind "
            "bekannte klinische Probleme bei Benzodiazepinen, werden hier aber nicht "
            "simuliert. In der Vergleichstabelle erscheinen sie als von Hand gesetzte "
            "Einstufungen."
        ),
    },
    "analysis_ketamine": {
        "tr": (
            "**Modelde.** mPFC'den BLA'ya giden sinaptik ağırlık, 0,15'lik başlangıç "
            "değerinden en fazla 0,50 kadar artırılır; bu, NMDA reseptör blokajından sonraki "
            "hızlı sinaptogenezi temsil eder. BLA giriş akımı %10 azaltılır ve küntleşme "
            "terimi küçüktür (0,05). Etki 50 ms civarında başlar, ardından 1200 ms'lik bir "
            "zaman sabitiyle söner.\n\n"
            "**Çalıştırmadan ne okunur.** Etki erken başlayıp sonra söndüğü için ilk 400 ms "
            "penceresi etkinin en güçlü olduğu döneme denk gelir. Bu nedenle azalma ölçüsü "
            "küçük ya da negatif çıkabilir: BLA aktivitesi, etki söndükçe yeniden yükselir.\n\n"
            "**Sınırlar.** Sönme, geçici klinik etkiyi ve tekrarlanan doz gereksinimini "
            "temsil eder; zaman seyri elle seçilmiştir."
        ),
        "en": (
            "**In the model.** The synaptic weight from mPFC onto BLA is raised from its "
            "baseline of 0.15 by up to 0.50, standing in for rapid synaptogenesis after NMDA "
            "receptor blockade. BLA input drive is reduced by 10% and the blunting term is "
            "small (0.05). The effect starts at about 50 ms and then decays with a time "
            "constant of 1200 ms.\n\n"
            "**What to read from the run.** Because the effect starts early and then decays, "
            "the first 400 ms window falls in the period when the effect is strongest. The "
            "reduction metric can therefore be small or negative: BLA activity rises again "
            "as the effect wears off.\n\n"
            "**Limits.** The decay stands in for the transient clinical effect and the need "
            "for repeated dosing; its time course is chosen by hand."
        ),
        "de": (
            "**Im Modell.** Das synaptische Gewicht vom mPFC auf die BLA wird von seinem "
            "Ausgangswert 0,15 um bis zu 0,50 erhöht; das steht für die schnelle "
            "Synaptogenese nach NMDA-Rezeptorblockade. Der BLA-Eingangsstrom wird um 10 % "
            "verringert, der Abstumpfungsterm ist klein (0,05). Die Wirkung setzt bei etwa "
            "50 ms ein und klingt dann mit einer Zeitkonstante von 1200 ms ab.\n\n"
            "**Was sich aus dem Lauf ablesen lässt.** Da die Wirkung früh einsetzt und dann "
            "abklingt, liegt das Fenster der ersten 400 ms in der Phase der stärksten "
            "Wirkung. Die Reduktionskennzahl kann deshalb klein oder negativ ausfallen: Die "
            "BLA-Aktivität steigt wieder, während die Wirkung nachlässt.\n\n"
            "**Grenzen.** Das Abklingen steht für die vorübergehende klinische Wirkung und "
            "die Notwendigkeit wiederholter Gaben; sein Zeitverlauf ist von Hand gewählt."
        ),
    },
    "analysis_iclem": {
        "tr": (
            "**Modelde.** 500 ms'den itibaren bir denetleyici, 20 ms'lik bir pencerede BLA "
            "ateşleme hızını kestirir. Kestirim 60 Hz'i aştığında mPFC'ye akım verir ve aynı "
            "adımda BLA'ya doğrudan, elle ayarlanmış bir hiperpolarize edici akım uygular. "
            "Kazanç, giriş akımı ya da küntleşme terimleri değiştirilmez.\n\n"
            "**Çalıştırmadan ne okunur.** Yukarıdaki ölçüler, bu çalıştırmada BLA "
            "aktivitesinin ne kadar değiştiğini ve 500 ms'den sonra stimülasyonun zamanın "
            "yüzde kaçında açık olduğunu verir. %100'e yakın bir değer, BLA hızının eşiğin "
            "üstünde kaldığını ve döngünün fiilen sürekli stimülasyon gibi davrandığını "
            "gösterir. NAc yalnızca BLA'dan aldığı girdi üzerinden değişir, çünkü bu koşulda "
            "küntleşme terimi uygulanmaz.\n\n"
            "**Sınırlar.** BLA'daki düşüşün bir kısmı, doğrudan uygulanan hiperpolarize edici "
            "akımla modele önceden konmuştur; dolayısıyla bu çalıştırma, tek başına mPFC "
            "stimülasyonunun BLA'yı kontrol edebildiğini göstermez. Cerrahi, donanım, dokuda "
            "algılama gürültüsü ve uzun vadeli etkiler modelin dışındadır. Çalıştırma, kapalı "
            "döngü fikrini bu varsayımlar altında örnekler; bir implantın ilaçtan üstün "
            "olduğuna dair kanıt değildir."
        ),
        "en": (
            "**In the model.** From 500 ms on, a controller estimates the BLA firing rate "
            "over a 20 ms window. When the estimate exceeds 60 Hz it injects current into "
            "mPFC and, in the same step, applies a hand-set hyperpolarising current directly "
            "to BLA. No gain, drive or blunting terms are changed.\n\n"
            "**What to read from the run.** The metrics above give how much BLA activity "
            "changed in this run and what fraction of the time after 500 ms stimulation was "
            "on. A value near 100% means the BLA rate stayed above the threshold and the loop "
            "behaved, in effect, like continuous stimulation. NAc changes only through its "
            "input from BLA, because no blunting term is applied in this condition.\n\n"
            "**Limits.** Part of the drop in BLA activity is built in by the direct "
            "hyperpolarising current, so this run does not show that mPFC stimulation alone "
            "would control BLA. Surgery, hardware, sensing noise in tissue and long-term "
            "effects are outside the model. The run illustrates the closed-loop idea under "
            "these assumptions; it is not evidence that an implant outperforms medication."
        ),
        "de": (
            "**Im Modell.** Ab 500 ms schätzt ein Regler die BLA-Feuerungsrate über ein "
            "Fenster von 20 ms. Überschreitet die Schätzung 60 Hz, speist er Strom in den "
            "mPFC ein und legt im selben Schritt einen von Hand gesetzten "
            "hyperpolarisierenden Strom direkt an die BLA an. Verstärkungs-, Eingangs- und "
            "Abstumpfungsterme bleiben unverändert.\n\n"
            "**Was sich aus dem Lauf ablesen lässt.** Die Kennzahlen oben geben an, wie stark "
            "sich die BLA-Aktivität in diesem Lauf geändert hat und in welchem Anteil der "
            "Zeit nach 500 ms die Stimulation aktiv war. Ein Wert nahe 100 % bedeutet, dass "
            "die BLA-Rate über der Schwelle blieb und sich der Regelkreis praktisch wie eine "
            "Dauerstimulation verhielt. Der NAc ändert sich nur über seinen Eingang aus der "
            "BLA, da in dieser Bedingung kein Abstumpfungsterm angewendet wird.\n\n"
            "**Grenzen.** Ein Teil des Rückgangs der BLA-Aktivität ist durch den direkten "
            "hyperpolarisierenden Strom eingebaut; der Lauf zeigt also nicht, dass "
            "mPFC-Stimulation allein die BLA kontrollieren würde. Operation, Hardware, "
            "Messrauschen im Gewebe und Langzeiteffekte liegen außerhalb des Modells. Der "
            "Lauf veranschaulicht die Closed-Loop-Idee unter diesen Annahmen; er ist kein "
            "Beleg dafür, dass ein Implantat Medikamenten überlegen ist."
        ),
    },

    # ── Closed-loop comparison (shown under the drug conditions) ──
    "iclem_recommendation": {
        "tr": (
            "Modeldeki ilaç koşulları kazanç, giriş akımı ve küntleşme terimlerini ağın "
            "tamamında değiştirir. Kapalı döngü koşulu bunlara dokunmaz; yalnızca BLA hız "
            "kestirimi eşiği aştığında mPFC'yi uyarır ve BLA'ya doğrudan bir akım uygular. "
            "Aşağıdaki sayılar, iki koşulun bu modelde ve bu varsayımlar altında NAc "
            "aktivitesini nasıl değiştirdiğini verir. Gerçek bir cihazın bunu yapıp "
            "yapamayacağı burada ele alınmaz."
        ),
        "en": (
            "The drug conditions in the model change gain, drive and blunting terms across "
            "the whole network. The closed-loop condition leaves those untouched; it only "
            "stimulates mPFC, and applies a direct current to BLA, when the BLA rate estimate "
            "crosses the threshold. The figures below give how each of the two conditions "
            "changed NAc activity in this model, under these assumptions. Whether a real "
            "device could do this is not addressed here."
        ),
        "de": (
            "Die Medikamentenbedingungen im Modell verändern Verstärkungs-, Eingangs- und "
            "Abstumpfungsterme im gesamten Netzwerk. Die Closed-Loop-Bedingung lässt diese "
            "unberührt; sie stimuliert den mPFC und legt einen direkten Strom an die BLA an, "
            "nur wenn die geschätzte BLA-Rate die Schwelle überschreitet. Die Werte unten "
            "geben an, wie die beiden Bedingungen die NAc-Aktivität in diesem Modell und "
            "unter diesen Annahmen verändert haben. Ob ein reales Gerät das leisten könnte, "
            "wird hier nicht behandelt."
        ),
    },

    # ── Mechanism details ──
    "detail_ssri": {
        "tr": {
            "Mekanizma": "Sinaptik serotonin geri alımını bloke eder; 5-HT düzeyi artar",
            "Modeldeki karşılığı": "Global sinaptik kazanç +%10, 800 ms'de ortalanmış sigmoid başlangıç, küntleşme 0,40",
            "Klinik gecikmenin nedeni": "Reseptör uyumu haftalar sürer",
            "Ana zayıflık": "Hedef seçiciliği yoktur; tüm serotonerjik yolaklar etkilenir",
        },
        "en": {
            "Mechanism": "Blocks synaptic serotonin reuptake; 5-HT levels rise",
            "Counterpart in the model": "Global synaptic gain +10%, sigmoid onset centred at 800 ms, blunting 0.40",
            "Reason for the clinical delay": "Receptor adaptation takes weeks",
            "Main limitation": "No target selectivity; all serotonergic pathways are affected",
        },
        "de": {
            "Mechanismus": "Blockiert die synaptische Serotonin-Wiederaufnahme; der 5-HT-Spiegel steigt",
            "Entsprechung im Modell": "Globale synaptische Verstärkung +10 %, sigmoider Wirkungseintritt um 800 ms, Abstumpfung 0,40",
            "Grund der klinischen Verzögerung": "Die Rezeptoradaptation dauert Wochen",
            "Hauptschwäche": "Keine Zielselektivität; alle serotonergen Bahnen sind betroffen",
        },
    },
    "detail_benzo": {
        "tr": {
            "Mekanizma": "GABA-A reseptörünün pozitif allosterik modülasyonu; inhibitör tonus artar",
            "Modeldeki karşılığı": "mPFC-BLA inhibisyonu +%50, gecikmesiz başlangıç, BLA giriş akımı -%60, küntleşme 0,20",
            "Klinik gecikmenin nedeni": "Gecikme yoktur; dakikalar içinde etki eder",
            "Ana zayıflık": "Tolerans, bağımlılık, bilişsel baskılanma ve rebound",
        },
        "en": {
            "Mechanism": "Positive allosteric modulation of the GABA-A receptor; inhibitory tone increases",
            "Counterpart in the model": "mPFC-BLA inhibition +50%, immediate onset, BLA drive -60%, blunting 0.20",
            "Reason for the clinical delay": "None; it acts within minutes",
            "Main limitation": "Tolerance, dependence, cognitive suppression and rebound",
        },
        "de": {
            "Mechanismus": "Positive allosterische Modulation des GABA-A-Rezeptors; der inhibitorische Tonus nimmt zu",
            "Entsprechung im Modell": "mPFC-BLA-Hemmung +50 %, sofortiger Wirkungseintritt, BLA-Eingangsstrom -60 %, Abstumpfung 0,20",
            "Grund der klinischen Verzögerung": "Keine; die Wirkung tritt innerhalb von Minuten ein",
            "Hauptschwäche": "Toleranz, Abhängigkeit, kognitive Dämpfung und Rebound",
        },
    },
    "detail_ketamine": {
        "tr": {
            "Mekanizma": "NMDA blokajı, ardından glutamat artışı, AMPA upregülasyonu ve sinaptogenez",
            "Modeldeki karşılığı": "mPFC-BLA ağırlığı 0,15'ten en fazla +0,50, hızlı başlangıç, 1200 ms zaman sabitiyle sönme",
            "Klinik gecikmenin nedeni": "Saatler; sinaptik yeniden yapılanma gerekir",
            "Ana zayıflık": "Etki geçicidir; haftada 1-2 doz tekrarı gerekir",
        },
        "en": {
            "Mechanism": "NMDA blockade, followed by a glutamate surge, AMPA upregulation and synaptogenesis",
            "Counterpart in the model": "mPFC-BLA weight raised from 0.15 by up to 0.50, rapid onset, decay with a 1200 ms time constant",
            "Reason for the clinical delay": "Hours; synaptic remodelling is required",
            "Main limitation": "The effect is transient; dosing is repeated once or twice a week",
        },
        "de": {
            "Mechanismus": "NMDA-Blockade, gefolgt von Glutamatanstieg, AMPA-Hochregulation und Synaptogenese",
            "Entsprechung im Modell": "mPFC-BLA-Gewicht von 0,15 um bis zu 0,50 erhöht, schneller Wirkungseintritt, Abklingen mit Zeitkonstante 1200 ms",
            "Grund der klinischen Verzögerung": "Stunden; synaptischer Umbau ist erforderlich",
            "Hauptschwäche": "Die Wirkung ist vorübergehend; die Gabe wird ein- bis zweimal pro Woche wiederholt",
        },
    },
    "detail_iclem": {
        "tr": {
            "Mekanizma": "Algıla, çöz, uyar adımlarından oluşan kapalı döngü",
            "Modeldeki karşılığı": "20 ms pencerede eşik (60 Hz) denetimi, mPFC'ye akım, BLA'ya doğrudan elle ayarlanmış hiperpolarize edici akım",
            "Klinik gecikmenin nedeni": "Modelde gecikme yoktur; döngü milisaniyeler içinde tepki verir",
            "Ana zayıflık": "Cerrahi implantasyon gerektirir (invaziv); etkinliği burada gösterilmemiştir",
        },
        "en": {
            "Mechanism": "Closed loop of sensing, decoding and stimulating",
            "Counterpart in the model": "Threshold check (60 Hz) on a 20 ms window, current into mPFC, hand-set hyperpolarising current directly to BLA",
            "Reason for the clinical delay": "None in the model; the loop responds within milliseconds",
            "Main limitation": "Requires surgical implantation (invasive); efficacy is not shown here",
        },
        "de": {
            "Mechanismus": "Regelkreis aus Messen, Dekodieren und Stimulieren",
            "Entsprechung im Modell": "Schwellenprüfung (60 Hz) über ein 20-ms-Fenster, Strom in den mPFC, von Hand gesetzter hyperpolarisierender Strom direkt auf die BLA",
            "Grund der klinischen Verzögerung": "Im Modell keine; der Regelkreis reagiert innerhalb von Millisekunden",
            "Hauptschwäche": "Erfordert eine chirurgische Implantation (invasiv); die Wirksamkeit ist hier nicht gezeigt",
        },
    },

    # ── Footer ──
    "footer": {
        "tr": (
            "IC-LEM simülasyonu, \"Beyond the Pill\" projesi. Eğitim ve araştırma amaçlıdır; "
            "klinik karar desteği sağlamaz."
        ),
        "en": (
            "IC-LEM simulation, \"Beyond the Pill\" project. For teaching and research only; "
            "it does not provide clinical decision support."
        ),
        "de": (
            "IC-LEM-Simulation, Projekt \"Beyond the Pill\". Nur für Lehre und Forschung; "
            "keine klinische Entscheidungsunterstützung."
        ),
    },
}


def t(key, lang="tr"):
    """Retrieve translation. Falls back to Turkish if key or lang missing."""
    entry = T.get(key, {})
    return entry.get(lang, entry.get("tr", f"[{key}]"))
