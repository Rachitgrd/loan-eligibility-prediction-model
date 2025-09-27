async function handleSubmit(event) {
  event.preventDefault();
  const get = id => document.getElementById(id).value;

  const payload = {
    Gender: get("Gender"),
    Married: get("Married"),
    Dependents: get("Dependents"),
    Education: get("Education"),
    Self_Employed: get("Self_Employed"),
    ApplicantIncome: get("ApplicantIncome"),
    CoapplicantIncome: get("CoapplicantIncome"),
    LoanAmount: get("LoanAmount"),
    Loan_Amount_Term: get("Loan_Amount_Term"),
    Credit_History: get("Credit_History"),
    Property_Area: get("Property_Area")
  };

  // basic UI feedback
  const output = document.getElementById("output");
  output.style.display = "block";
  output.textContent = "Predicting...";

  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (!resp.ok) {
      const err = await resp.json();
      output.textContent = "Error: " + (err.error || resp.statusText);
      return;
    }

    const data = await resp.json();
    const prob = data.probability_positive !== null ? ` (probability positive: ${ (data.probability_positive*100).toFixed(2) }%)` : "";
    const label = data.label === "Y" ? "APPROVED" : "REJECTED";
    output.innerHTML = `<strong>Result:</strong> ${label} <br> Model output: ${data.prediction} ${prob}`;
  } catch (e) {
    output.textContent = "Request failed: " + e.toString();
  }
}
