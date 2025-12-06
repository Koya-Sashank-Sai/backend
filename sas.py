# import React, { useEffect, useState } from "react";

# function App() {
#   const [students, setStudents] = useState([]);

#   useEffect(() => {
#     fetch("http://localhost:8000/students")
#       .then((res) => res.json())
#       .then((data) => setStudents(data))
#       .catch((err) => console.error(err));
#   }, []);

#   // Function to explain risk reasoning
#   const explainRisk = (s) => {
#     if (s.risk_level === "High") {
#       return "Likely to drop out. Needs urgent intervention.";
#     }
#     if (s.risk_level === "Medium") {
#       return "Moderate risk. Monitor attendance and performance.";
#     }
#     return "Low risk. Student is stable.";
#   };

#   return (
#     <div style={{ padding: "20px" }}>
#       <h2>Student Dropout Risk Report</h2>

#       <table border="1" cellPadding="8">
#         <thead>
#           <tr>
#             <th>Student ID</th>
#             <th>Class</th>
#             <th>Risk Level</th>
#             <th>Risk Score</th>
#             <th>Explanation</th>
#           </tr>
#         </thead>
#         <tbody>
#           {students.map((s) => (
#             <tr key={s.student_id}>
#               <td>{s.student_id}</td>
#               <td>{s.class}</td>
#               <td>{s.risk_level}</td>
#               <td>{s.predicted_dropout_risk_score_2024_25.toFixed(2)}</td>
#               <td>{explainRisk(s)}</td>
#             </tr>
#           ))}
#         </tbody>
#       </table>
#     </div>
#   );
# }

# export default App;
