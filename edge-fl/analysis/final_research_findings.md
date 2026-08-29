# Final Research Findings

## Research extension

The original research evaluated federated learning for household energy forecasting in a software-based environment.

The new extension investigates whether the developed GRU–FedAvg approach can operate with a real resource-constrained Raspberry Pi federated client.

The Raspberry Pi represents House 1 and keeps its REFIT household data locally. Other households are represented by clients running in WSL on the laptop.

This is therefore a hybrid hardware-in-the-loop federated deployment rather than a fully physical multi-house deployment.


## 1. Original federated learning experiments

The original experiments investigated:

- number of federated clients;
- number of communication rounds;
- IID versus non-IID data distributions.

The highest R² observed in the experiment table was:

- 10 clients;
- 10 federated rounds;
- non-IID configuration;
- R² = 0.652454;
- MAE = 0.032511;
- RMSE = 0.070677.

Increasing the number of rounds did not produce monotonically better performance.

For the 10-client experiments:

- 5 rounds: R² = 0.637315;
- 10 rounds: R² = 0.652454;
- 20 rounds: R² = 0.526661.

The IID experiment slightly outperformed the corresponding non-IID experiment:

- IID R² = 0.269457;
- non-IID R² = 0.239168.


## 2. Raspberry Pi feasibility

A Raspberry Pi 4 successfully executed the same GRU forecasting architecture used for the edge validation.

Model size:

- 154,881 trainable parameters.

The Raspberry Pi repeatedly completed:

- preprocessing;
- local GRU training;
- model update exchange;
- FedAvg participation;
- evaluation of the aggregated global model.

This demonstrates that the developed federated forecasting workflow can operate on real ARM-based edge hardware.


## 3. Raspberry Pi resource results

Across the repeated two-client hybrid experiments:

- mean local Pi training time = 13.96 minutes;
- training-time standard deviation = 4.59 seconds;
- mean peak process RAM = approximately 1,675 MB;
- mean system CPU utilisation = approximately 34%;
- maximum observed CPU temperature = 59.89 °C.

The very small variation in training time across repeated runs indicates stable computational behaviour on the Raspberry Pi.


## 4. Matched Raspberry Pi versus laptop comparison

House 1 was executed using the same dataset and model configuration on two hardware environments.

Raspberry Pi:

- mean local training time = 13.96 minutes.

Laptop / WSL:

- local training time = 4.34 minutes.

The Raspberry Pi therefore required approximately 3.21 times longer for local training.

At the complete synchronous federated-round level:

- hybrid Pi + laptop = approximately 17.00 minutes;
- laptop + laptop = approximately 5.42 minutes.

The hybrid round was approximately 3.13 times slower.


## 5. Forecasting behaviour under different hardware

For House 1:

Raspberry Pi repeated-run mean:

- MAE = 0.025658;
- RMSE = 0.045250;
- R² = 0.216127.

Laptop control:

- MAE = 0.028008;
- RMSE = 0.045805;
- R² = 0.196849.

The results are in a comparable range.

These measurements should not be interpreted as evidence that Raspberry Pi hardware improves forecasting accuracy. Small differences can result from neural-network initialization, optimisation, dropout, and other stochastic training effects.

The main hardware impact observed was computational time rather than a collapse in forecasting behaviour.


## 6. Synchronous federated-learning straggler effect

The experiments demonstrate the practical straggler effect of synchronous FedAvg.

The faster laptop client completed local training significantly earlier than the Raspberry Pi, but aggregation could not continue until the slower Pi client returned its model update.

This caused the complete hybrid federated round to take approximately 3.13 times longer than the matched laptop-only control.

Edge-device computational capability can therefore become an important bottleneck in synchronous federated deployments.


## 7. Five-client hardware-in-the-loop deployment

The deployment was expanded to five federated households:

- House 1: Raspberry Pi 4;
- Houses 2–5: WSL laptop clients.

All five clients successfully participated.

Result:

- 5/5 clients sampled;
- 5/5 training results received;
- 0 training failures;
- 5/5 evaluation results received;
- 0 evaluation failures.

Federated results after one round:

- MAE = 0.028147;
- RMSE = 0.049249;
- R² = 0.203494;
- round time = 17.01 minutes.

This demonstrates that the physical Raspberry Pi client can participate successfully in a larger heterogeneous federated deployment.


## 8. Client availability experiment

A second deployment was conducted with House 1 / Raspberry Pi unavailable.

The minimum participation requirement was configured for four clients.

Remaining clients:

- House 2;
- House 3;
- House 4;
- House 5.

The federation completed successfully:

- 4/4 clients sampled;
- 4/4 results received;
- 0 failures.

Results:

- round time = 8.26 minutes;
- MAE = 0.027713;
- RMSE = 0.052230;
- R² = 0.160655.

This demonstrates that federated training can continue when one expected edge household is unavailable, provided that the strategy's minimum-participation requirement permits training with the remaining clients.

This experiment represents client unavailability before the round. It does not represent a mid-round network failure.


## 9. Data locality and privacy interpretation

Household datasets remained local to their corresponding federated clients during training.

The Raspberry Pi trained using its local House 1 REFIT data and exchanged model information with the federated server rather than transferring its raw household CSV data.

This improves data locality and reduces direct raw-data exposure compared with centralized collection.

However, standard federated learning alone should not be described as guaranteeing privacy.

Formal privacy protection would require additional mechanisms such as differential privacy, secure aggregation, or related privacy-preserving techniques.


## 10. Main conclusion

The Raspberry Pi extension successfully moved the project beyond a purely software-simulated federated-learning environment.

The developed GRU–FedAvg workflow operated on a real Raspberry Pi 4 edge client, participated successfully in both two-client and five-client federated configurations, and maintained stable resource behaviour.

Forecasting behaviour remained comparable to the matched laptop control, while the major practical cost was computation time.

The Raspberry Pi required approximately 3.21 times longer local training, resulting in approximately 3.13 times longer synchronous federated rounds.

The experiments therefore demonstrate both the feasibility and the practical limitations of deploying federated household energy forecasting on resource-constrained edge hardware.


## Key limitations

The edge validation has several limitations:

- only one federated household was deployed on physical Raspberry Pi hardware;
- other clients remained software clients on one laptop;
- the new edge experiments used one federated round;
- the availability experiment tested pre-round unavailability rather than a mid-round failure;
- network measurements include total interface traffic and should not be interpreted as pure model-transfer cost;
- no differential privacy or secure aggregation was implemented;
- edge accuracy results should not be directly compared with the original multi-round simulation results as if the experimental configurations were identical.

Future work could deploy multiple physical edge devices, investigate longer-running federated training, test asynchronous aggregation, evaluate communication optimisation, and introduce formal privacy mechanisms.
