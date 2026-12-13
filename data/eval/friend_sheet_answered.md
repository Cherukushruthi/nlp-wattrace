# Reading check: please answer from the passages only

For each question, read the passages and write a short answer (1-2 sentences, with numbers and units). If the passages do not contain the answer, write NOT FOUND. Do not use the internet or other knowledge.


## Question 1
**How much water does the median Gemini Apps text prompt consume?**


*Passage from D13, page 1:*
> Infrastructure How much energy does Google’s AI use? We did the math August 21, 2025 Amin Vahdat Chief Technologist & SVP, AI & Infrastructure Jeff Dean Chief Scientist, Google DeepMind and Google Research Try Gemini today The front door to AI in the workplace Try now AI is unlocking scientific breakthroughs, improving healthcare and education, and could add trillions to the global economy. Understanding AI’s footprint is crucial, yet thorough data on the energy and environmental impact of AI inference — the use of a trained AI model to make predictions or generate text or images — has been limited. As more users use AI systems, the importance of inference efficiency rises. That’s why we’re releasing a technical paper detailing our comprehensive methodology for measuring the energy, emissions, and water impact of Gemini prompts. Using this methodology, we estimate the median Gemini Apps text prompt uses 0.24 watt-hours (Wh) of energy, emits 0.03 grams of carbon dioxide equivalent (gCO 2 e), and consumes 0.26 milliliters (or about five drops) of water 1 — figures that are substantially lower than many public estimates. The per-prompt energy impact is equivalent to watching TV for less than nine seconds.


*Passage from D15, page 8:*
> • Custom-built hardware: We design our TPUs from the ground up to give higher performance per watt. Our AI models and TPUs are co-designed, ensuring our software takes full advantage of our hardware. Our latest genera- tion, Ironwood, is 30x more energy-efficient than our first publicly-available TPU. • Optimized idling: Our serving stack makes highly effi- cient use of CPUs and minimizes accelerators idling by dynamically moving models based on demand in near- real-time, rather than a “set it and forget” approach. • ML software stack: Our XLA ML compiler [26], Pallas kernels [27], and Pathways [28] systems enable model computations expressed in higher-level systems like JAX to be run efficiently on our accelerators serving hardware. • Ultra-efficient data centers: Google data centers are among the industry’s most efficient, operating at a fleet- wide average PUE of 1.09—only 9% over zero overhead— and delivering over six times more computing power per unit of electricity than five years ago [41].


**Your answer:** 0.26 milliliters (about five drops) of water per median Gemini Apps text prompt.


## Question 2
**What is the average power usage effectiveness (PUE) of Google's data centre fleet?**


*Passage from D15, page 8:*
> • Custom-built hardware: We design our TPUs from the ground up to give higher performance per watt. Our AI models and TPUs are co-designed, ensuring our software takes full advantage of our hardware. Our latest genera- tion, Ironwood, is 30x more energy-efficient than our first publicly-available TPU. • Optimized idling: Our serving stack makes highly effi- cient use of CPUs and minimizes accelerators idling by dynamically moving models based on demand in near- real-time, rather than a “set it and forget” approach. • ML software stack: Our XLA ML compiler [26], Pallas kernels [27], and Pathways [28] systems enable model computations expressed in higher-level systems like JAX to be run efficiently on our accelerators serving hardware. • Ultra-efficient data centers: Google data centers are among the industry’s most efficient, operating at a fleet- wide average PUE of 1.09—only 9% over zero overhead— and delivering over six times more computing power per unit of electricity than five years ago [41].


**Your answer:** The fleet-wide average PUE is 1.09, i.e. only 9% over zero overhead.


## Question 3
**How much electricity do data centres in India use?**


*Passage from D18, page 58:*
> Figure 2.6 ⊳ Electricity consumption of data centres by region, 2005-2024 IEA. CC BY 4.0. The acceleration in data centre electricity consumption observed in 2017 was mainly driven by the United States and, to a lesser extent, by China Data centres account for slightly less than 2% of Europe’s electricity consumption, a share that is higher than China’s (1.1%). However, in absolute terms, Europe’s consumption is lower, at an estimated 70 TWh in 2024. Europe’s share of the global electricity consumption of data centres has decreased over the past decade but still represents slightly above 15%. In Japan, we estimate that data centres account for less than 20 TWh of electricity consumption (about 2% of Japan’s total consumption, on a par with Europe). We estimate that data centres account for around 9 TWh of consumption in India (Box 2.2), or about 0.5% of total consumption. However, the sector appears poised for rapid growth. Box 2.2 ⊳ Country focus: India India has a thriving ICT sector, with the value of IT exports steadily growing to over USD 200 billion in 2024. By comparison, the world’s largest oil exporter earned USD 220 billion on export revenues that year.


**Your answer:** Around 9 TWh, which is about 0.5% of India's total electricity consumption.


## Question 4
**How much latency does moving workloads between European data centres add?**


*Passage from D18, page 103:*
> Additionally, workloads can be shifted over time and across data centres. Virtualisation allows scheduling based on grid conditions, prioritising times or locations with lower congestion. This flexibility is particularly beneficial for AI training and some kinds of AI inference that are not sensitive to latency. However, any such scheduling needs to balance the financial goal of maximising GPU utilisation rates (Box 2.9). This flexibility option does not apply equally across all data centres, with those hosting third-party applications having lower control over their workloads. Such workload management strategies are still in their infancy, but the industry does have some experience with analogous practices. For example, when they face low utilisation rates, Microsoft, Amazon and Google offer spare capacity at discounts of up to 90%, in exchange for the flexibility of interruptibility without notice. Shifting workloads across European data centres increases video call latency by only 10%, a negligible impact for most applications (Kelly, et al., 2016). Moreover, studies suggest that 30-50% of workloads are delay tolerant, a figure likely to rise with the uptake of AI training and inference (BNEF, 2021). Figure 2.31 ⊳ Technical daily flexibility potential from data centres, 2030 and 2035 IEA. CC BY 4.0.


**Your answer:** It adds only about 10% to video call latency (Kelly et al., 2016), described as negligible for most applications.


## Question 5
**What is the main source of electricity for data centres in the United States today?**


*Passage from D18, page 87:*
> However, the rising deployment of renewables, and later nuclear, is expected to slow the growth of fossil fuel power generation after 2030. With a share of over 40%, natural gas is currently the biggest source of electricity for data centres in the United States, followed by renewables – mostly solar PV and wind – at 24%, as well as nuclear and coal power with shares of around 20% and 15%, respectively. As demand growth is particularly rapid over the next five years, natural gas is the largest source of additional supply, adding over 130 TWh of annual generation until 2030. Utilities are revising their integrated resource plans, with the construction of additional gas-fired power plants planned across the country, some of them to support the increase in data centre loads (see Box 2.6). Furthermore, some data centre operators are partnering with utilities and energy companies to expand gas-fired capacity, some of it directly co-located with data centres. Renewables are the second-largest source of additional electricity supply, adding 110 TWh to data centre electricity supply between 2024 and 2030.


**Your answer:** Natural gas, with a share of over 40% (followed by renewables at 24%, nuclear around 20%, coal around 15%).


## Question 6
**How much did Google's energy per median Gemini prompt fall over one year?**


*Passage from D16, page 1:*
> Measuring the environmental impact of delivering AI at Google Scale The transformative power of AI is undeniable - but as user adoption accelerates, so does the need to understand and mitigate the environmental impact of AI serving. However, no studies have measured AI serving environmental metrics in a production environment. This paper addresses this gap by proposing and executing a comprehensive methodology for measuring the energy usage, carbon emissions, and water consumption of AI inference workloads in a large-scale, AI production environment. Our approach accounts for the full stack of AI serving infrastructure - including active AI accelerator power, host system energy, idle machine capacity, and data center energy overhead. Through detailed instrumentation of Google's AI infrastructure for serving the Gemini AI assistant, we find the median Gemini Apps text prompt consumes 0.24 Wh of energy - a figure substantially lower than many public estimates. We also show that Google's software efficiency efforts and clean energy procurement have driven a 33x reduction in energy consumption and a 44x reduction in carbon footprint for the median Gemini Apps text prompt over one year.


*Passage from D15, page 1:*
> Cooper Elsworth, Keguo Huang, David Patterson, Ian Schneider, Robert Sedivy, Savannah Goodman, Ben Townsend, Parthasarathy Ranganathan, Jeff Dean, Amin Vahdat, Ben Gomes, and James Manyika Google, Mountain View, CA, USA Abstract The transformative power of AI is undeniable—but as user adoption accelerates, so does the need to understand and mitigate the environmental impact of AI serving. However, no studies have measured AI serving environmental metrics in a production environment. This paper addresses this gap by proposing and executing a comprehensive methodology for measuring the energy usage, carbon emissions, and water consumption of AI inference workloads in a large-scale, AI production environment. Our approach accounts for the full stack of AI serving infrastructure—including active AI accelerator power, host system energy, idle machine capacity, and data center energy overhead. Through detailed instrumentation of Google’s AI infrastructure for serving the Gemini AI assistant, we find the median Gemini Apps text prompt consumes 0.24 Wh of energy—a figure substantially lower than many public estimates. We also show that Google’s software efficiency efforts and clean energy procurement have driven a 33x reduction in energy consumption and a 44x reduction in carbon footprint for the median Gemini Apps text prompt over one year.


**Your answer:** It fell 33x (energy per median Gemini Apps text prompt) over one year; the carbon footprint fell 44x over the same period.


## Question 7
**What did US data centres consume around 2018, and what share was that?**


*Passage from D06, page 52:*
> Figure 5.4. Network electricity by port speed, with InfiniBand switches. Total Electricity Use Figure 5.5 presents total annual data center energy use from 2014 to 2023 along with a future scenario range of total data center energy use in 2024 and 2028. Data center energy use remained fairly stable between 2014–2016 at about 60 TWh. Energy use began to increase as the amount of accelerated AI servers in the server stock begins to become significant in 2017, and by 2018 data centers consumed about 76 TWh, representing 1.9% of total U.S. electricity consumption. U.S. data center energy use continued to grow at an increasing rate, reaching 176 TWh by 2023, representing 4.4% of total U.S. electricity consumption. After 2023, total data center energy use is presented as a range to reflect various scenarios of future equipment shipments and operational practices, as well as variations in cooling energy use. The equipment variations are based on the range of GPU shipments, average operational power and operational time of GPU-accelerated servers, as previously outlined for the future range of server electricity use.


**Your answer:** About 76 TWh, representing 1.9% of total U.S. electricity consumption.


## Question 8
**Which two countries account for nearly 80% of global data centre electricity growth to 2030?**


*Passage from D03, page 1:*
> However, in the wider context, a 3% share in 2030 means that data centre share in global electricity demand remains limited. Electricity consumption in accelerated servers, which is mainly driven by AI adoption, is projected to grow by 30% annually in the Base Case, while conventional server electricity consumption growth is slower at9% per year. Accelerated servers account for almost half of the net increase in global data centre electricity consumption, while conventional servers account for only around 20%. Other IT equipment, and infrastructure (cooling and other infrastructure) demand account for around 10% and 20% of the net increase respectively. All three types of data centres – enterprise, colocation and server provider, and hyperscale – contribute to the growth in electricity consumption. Regional outlook The United States, China and Europe are projected to remain the largest regions for data centre electricity demand over the coming years. However, other regions are experiencing strong growth in data centre development, positioning them to play increasingly important roles in the global data centre landscape.


**Your answer:** NOT FOUND. The passages say the United States and China are the largest and fastest-growing regions, but they give no "nearly 80%" figure for the two together.


## Question 9
**What would Google's carbon footprint per median prompt be under a location-based approach, according to critics?**


*Passage from D17, page 1:*
> Something is better than nothing. It is a big step forward from back of the envelope measurements ( guilty as charged ) and maybe they are paving the way for more detailed studies in the future. Hardware manufacturing costs and end of life costs are included Greenwashing We can criticize Google’s paper because: It lacks accumulative figures - ideally we would like to know the total impact of their LLM services and what percentage of Google’s total footprint they account for. The authors do not define what the median prompt looks like, e.g. how long is it and how long is the response it elicits They used the median energy consumption than the average. Yes, you read right. This can be viewed as either positive or negative. The median “hides” the effect of high complexity use cases, e.g. very complex reasoning tasks or summaries of very long texts. Carbon emissions are reported using the market based approach (relying on energy procurement certificates) and not location-based grid data that shows the actual carbon emissions of the energy they used. Had they used the location based approach, the carbon footprint would have been 0.09 gCO2e per median prompt and not 0.03 gCO2e.


**Your answer:** 0.09 gCO2e per median prompt under the location-based approach, versus the reported 0.03 gCO2e (market-based).


## Question 10
**What part of Google's 0.24 Wh per prompt comes from the AI accelerator?**


*Passage from D15, page 7:*
> Results This section presents the environmental impact metrics for the Gemini Apps AI assistant, calculated using both an existing, nar- rower measurement standard and our proposed comprehensive methodology (see Figure 1). The results highlight the signifi- cant differences between the two approaches and underscore the importance of a full-stack measurement framework. 4.1 Gemini Energy Consumption Applying our comprehensive measurement methodology, we find that the median energy consumption for a Gemini Apps text prompt in May 2025 is 0.24 Wh. As Table 1 and Figure 3 show, the primary energy draw originates from the active AI Acceler- ator power (0.14 Wh, 58% of total) and the necessary host CPU & DRAM power (0.06 Wh, 25%). The energy consumed by provisioned idle machines and the data center overhead (PUE) each contribute 0.02 Wh (10% and 8% respectively). This sug- gests that a scaling of 1.72 would need to be applied to active AI accelerator energy consumption to include the energy con- sumed in a production serving environment, compared to a 2 times scaling from existing estimates [21]. In contrast, when applying a methodology aligned with a more narrow, existing approach (Figure 1), the calculated energy consumption is only 0.10 Wh per prompt.


**Your answer:** 0.14 Wh, which is 58% of the 0.24 Wh total.


## Question 11
**How does the share of electricity used by data centres in the US in 2023 compare with the global share in 2024?**


*Passage from D08, page 1:*
> The Department continues to develop advanced technologies and leverage its resources to meet rising electricity demand in the United States while maintaining a reliable, affordable, and secure national energy system. “The United States has seen an incredible investment in artificial intelligence and other breakthrough technologies over the last decade and a half, and this industrial renaissance has created greater demand on our domestic energy supply,” said U.S. Energy Secretary Jennifer M. Granholm. “We can meet this growth with clean energy. Lawrence Berkeley National Laboratory’s report on data center energy usage crucially underscores why the Department of Energy has developed and is deploying technologies to enable continued economic growth across American industries.” The report finds that data centers consumed about 4.4% of total U.S. electricity in 2023 and are expected to consume approximately 6.7 to 12% of total U.S. electricity by 2028. The report indicates that total data center electricity usage climbed from 58 TWh in 2014 to 176 TWh in 2023 and estimates an increase between 325 to 580 TWh by 2028. DOE is leveraging its resources to meet increasing electricity demand while improving critical infrastructure and advancing American economic competitiveness.


*Passage from D02, page 1:*
> This investment boom has led to growing concerns about skyrocketing electricity demand. Data centres accounted for around 1.5% of the world’s electricity consumption in 2024, or 415 terawatt-hours (TWh). The United States accounted for the largest share of global data centre electricity consumption in 2024 (45%), followed by China (25%) and Europe (15%). Globally, data centre electricity consumption has grown by around 12% per year since 2017, more than four times faster than the rate of total electricity consumption. AI-focused data centres can draw as much electricity as power-intensive factories such as aluminium smelters, but they are much more geographically concentrated. Nearly half of data centre capacity in the United States is in five regional clusters. The sector accounts for substantial shares of electricity consumption in local markets. Electricity demand for data centres more than doubles by 2030 Data centre electricity consumption is set to more than double to around 945 TWh by 2030. This is slightly more than Japan’s total electricity consumption today. AI is the most important driver of this growth, alongside growing demand for other digital services. The United States accounts for by far the largest share of this projected increase, followed by China.


**Your answer:** The US share in 2023 (4.4%) is about three times the global share in 2024 (1.5%, or 415 TWh). Note the years differ.


## Question 12
**Do the IEA and the CRS agree on how much of a data centre's electricity goes to cooling?**


*Passage from D03, page 1:*
> Storage systems are devices used for centralised data storage and backup, and account for around 5% of electricity consumption. Networking equipment include switches to connect devices within the data centre, routers to direct traffic and load balancers to optimise performance. Networking equipment accounts for up to 5% of electricity demand. Cooling and environmental control refers to equipment that regulates temperature and humidity to keep IT equipment operating at optimal conditions. The share of cooling systems in total data centre consumption varies from about 7% for efficient hyperscale data centres to over 30% for less-efficient enterprise data centres. Uninterruptible power supply (UPS) batteries and backup power generators are there to keep the data centre powered during outages. Both UPS and backup generators are rarely used, but necessary to ensure the extremely high levels of reliability that data centres must meet. Other infrastructure, such as lighting and office equipment for on-site staff, etc. The share of these different components in data centre electricity consumption varies greatly by type of data centre, depending on the nature and efficiency of the equipment they have installed. IT equipment housed in racks Servers Storage systems UPS (uninterruptable power supply) Networking equipment Cooling Network connections Grid connection


*Passage from D11, page 7:*
> computing power and server systems account for roughly 40% of electricity consumption in a data center, while network and data storage equipment use about 10%.20 Each piece of the electronic IT equipment generates heat as it operates. Many chipsets incorporate a safety mechanism called “thermal throttling” that reduces the chip performance to prevent overheating and protect the hardware.21 Data centers require cooling systems to help dissipate the heat and maintain optimal performance and overall system stability. The cooling systems could account for another 38% to 40% of electricity consumption in a data center.22 (See Figure 1.) While general-purpose workloads typically require only CPUs, GPUs are considered better than CPUs for handling computation-intensive processes such as AI training.23 Under full workload conditions, a GPU performing AI training tasks may operate near its maximum capacity and draw power close to its maximum TDP over extended periods of time.


**Your answer:** No. One passage gives cooling as roughly 7% (efficient hyperscale) to over 30% (less-efficient enterprise), while the other says 38% to 40%. The passages do not name which source is the IEA and which is the CRS.


## Question 13
**What was US data centre electricity use in 2014: 58, 60 or 70 TWh?**


*Passage from D08, page 1:*
> The Department continues to develop advanced technologies and leverage its resources to meet rising electricity demand in the United States while maintaining a reliable, affordable, and secure national energy system. “The United States has seen an incredible investment in artificial intelligence and other breakthrough technologies over the last decade and a half, and this industrial renaissance has created greater demand on our domestic energy supply,” said U.S. Energy Secretary Jennifer M. Granholm. “We can meet this growth with clean energy. Lawrence Berkeley National Laboratory’s report on data center energy usage crucially underscores why the Department of Energy has developed and is deploying technologies to enable continued economic growth across American industries.” The report finds that data centers consumed about 4.4% of total U.S. electricity in 2023 and are expected to consume approximately 6.7 to 12% of total U.S. electricity by 2028. The report indicates that total data center electricity usage climbed from 58 TWh in 2014 to 176 TWh in 2023 and estimates an increase between 325 to 580 TWh by 2028. DOE is leveraging its resources to meet increasing electricity demand while improving critical infrastructure and advancing American economic competitiveness.


*Passage from D09, page 1:*
> Berkeley Lab Report Evaluates Increase in Electricity Demand from Data Centers Article Adapted from a Dec. 20, 2024 Department of Energy news release A recent report produced by the Department of Energy’s Lawrence Berkeley National Laboratory (Berkeley Lab), which outlines the energy use of data centers from 2014 to 2028, estimates that data center load growth has tripled over the past decade and is projected to double or triple by 2028. The 2024 Report on U.S. Data Center Energy Use, which was announced by the U.S. Department of Energy on Dec. 20, also found that U.S. electricity demand is projected to account for data center expansion and the rise of artificial intelligence (AI) applications, domestic manufacturing growth, and electrification of different industries. “There’s so much difference in the industry between when we looked at it in 2016 and when we look at it now,” said the report’s lead researcher, Arman Shehabi, a staff scientist in Berkeley Lab’s Energy Technologies Area. “By showing what the energy use is and, more importantly, what’s causing the growth in energy use, it helps us think about what opportunities there are for efficiencies.” Among the report’s key findings:


**Your answer:** 58 TWh (in 2014).


## Question 14
**Do the roughly 0.3 Wh and 0.34 Wh estimates for a ChatGPT prompt conflict?**


*Passage from D15, page 2:*
> The energy consumption of a typical ChatGPT prompt is estimated to be approximately 0.3 Wh. • EcoLogits [15]: This study defines a regression model for GPU power based on LLM Performance, CPU and DRAM model, and applies average data center PUE. For a small (50 output token) prompt, the EcoLogits calculator estimates a range from 1.83 Wh to 6.95 Wh. • Li et al., 2025 [16]: Researchers estimate that inference for the GPT-3 model in Microsoft’s U.S. data centers consume a 500 mL bottle of water for roughly 10 to 50 medium-length responses, which translates to approxi- mately 10-50 mL per prompt. • Sam Altman, 2025 [17]: In a June 2025 blog post, Ope- nAI CEO Sam Altman disclosed that an average ChatGPT prompt consumes approximately 0.34 Wh of energy and a very small amount of water (0.000085 gallons, or 0.3 mL). The disclosure provides no explanation of the mea- surement boundary or methodology used to arrive at this number, making it impossible to compare with other esti- mates or to understand which components of the serving stack were included.


**Your answer:** Not really: 0.3 Wh (approximate estimate) and 0.34 Wh (Sam Altman, June 2025) are close, differing by about 0.04 Wh. However, the passage notes Altman's figure comes with no stated methodology, so it cannot be properly compared.
