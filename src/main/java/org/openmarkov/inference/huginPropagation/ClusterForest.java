/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.model.graph.Graph;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.TablePotential;

import java.util.HashMap;
import java.util.List;
import java.util.ArrayList;
import java.util.Map;
import java.util.Iterator;

/**
 * Represent a tree of <code>ClustersOfVariable</code>.
 * @version 1.0
 * @author Manuel Arias
 * @author Francisco Javier Diez
 * @since OpenMarkov 1.0
 * @see org.openmarkov.inference.huginPropagation.ClusterOfVariables
 * @see org.openmarkov.inference.huginPropagation.HuginClique
 */
public abstract class ClusterForest extends Graph<ClusterOfVariables>
{
    // Attributes
    protected int numClusters;
    protected List<ClusterOfVariables> rootClusters;
    /**
     * this <code>Map</code> stores the smallest cluster containing each
     * variable.
     */
    protected Map<Variable, ClusterOfVariables> variables2Clusters;


    /** Order of elimination of variables */
    // An ArrayList keeps the insertion order
    protected List <Variable> variableEliminationOrder = new ArrayList<>();
    protected List <Variable> decisionVariables = new ArrayList<>();
    // Axuliary variables for the LIMID version of IDs
    private List<ClusterOfVariables> visitedCliques = new ArrayList<>();
    private List<ClusterOfVariables> decisionRootTreated = new ArrayList<>();
    private ClusterOfVariables decisionRootBeingTreated;
    private Variable decisionRootBeingTreatedVariable;
    private List <Variable> decisionRootBeingTreatedFamily;
    private List<ClusterOfVariables> decisionRootBeingTreatedNeighbours = new ArrayList<>();
    private HashMap<ClusterOfVariables,List<ClusterOfVariables>>  previousMessagesToBeDeleted = new HashMap<>();

    private List<TablePotential> allPreviousUtilities = new ArrayList<>();

    private boolean isFirstDecision;
    private boolean isLastDecision = false;
    private ClusterOfVariables previousRoot;
    private List<Variable> decisionRootAlredyTreatedVariable = new ArrayList<>();
    private boolean algorithmRefinementLIMID;

    // ** OUTPUTS OF THE RESOLUTION PHASE **//
    private HashMap<Variable, String> strategy = new HashMap<>();
    private TablePotential globalUtility;
    private boolean pathCalculated;

    // @@@ Profiling
    private long maxProbNetSizeCPTJT = Integer.MIN_VALUE;
    private long maxProbNetSizeVarJT = Integer.MIN_VALUE;;
    private boolean measureTimeJT;
    private boolean measureSizeJT;

    protected HashMap<Variable, String> getStrategy() {
        return strategy;
    }

    protected void setStrategy(HashMap<Variable, String> strategy) {
        this.strategy = strategy;
    }

    protected void addPolicyToStrategy (Variable variable, String stateName) {
        this.strategy.put(variable, stateName);
    }

    protected TablePotential getGlobalUtility() {
        return globalUtility;
    }

    protected void setGlobalUtility (TablePotential globalUtility) {
        this.globalUtility = globalUtility;
    }

    protected void setName (String name) {

    }

    // Constructors
    /** Empty constructor */
    public ClusterForest ()
    {
        rootClusters = new ArrayList<ClusterOfVariables> ();
        variables2Clusters = new HashMap<Variable, ClusterOfVariables> ();
    }

    /** @param rootCluster <code>ClusterOfVariables</code> */
    public ClusterForest (ClusterOfVariables rootCluster)
    {
        this ();
        rootClusters.add (rootCluster);
    }

    // Methods
    /** @return <code>ArrayList</code> of <code>ClusterOfVariables</code> */
    public List<ClusterOfVariables> getNodes ()
    {
        List<ClusterOfVariables> rootCliques = new ArrayList<>(getRootClusters ());
        List<ClusterOfVariables> cliques = new ArrayList<ClusterOfVariables> ();
        while (rootCliques.size () != 0)
        {
            int lastCliqueIndex = rootCliques.size () - 1;
            ClusterOfVariables cliqueToExpand = rootCliques.get (lastCliqueIndex);
            rootCliques.remove (lastCliqueIndex);
            List<ClusterOfVariables> children = cliqueToExpand.getChildren ();
            if (children.size () >= 0)
            {
                rootCliques.addAll (children);
            }
            cliques.add (cliqueToExpand);
        }
        return cliques;
    }

    /** @param cluster <code>ClusterOfVariables</code>. */
    public void addCluster (ClusterOfVariables cluster)
    {
        rootClusters.add (cluster);
    }

    /**
     * @param variable <code>Variable</code>.
     * @return One of the clusters containing the variable; more precisely, the
     *         cluster associated to that variable in the <code>hashMap</code>
     *         variables2Clusters.
     */
    public ClusterOfVariables getCluster (Variable variable)
    {
        return variables2Clusters.get (variable);
    }

    /**
     * @param decisionFamily family of the decision
     * @return One of the cluster containing the family of the variable in the probNet
     */
    public ClusterOfVariables getClusterContainsFamily (List<Variable> decisionFamily)
    {
        ClusterOfVariables clusterContainsFamily = null;
        Iterator<ClusterOfVariables> nodesIterator = getNodes().iterator();
        while (nodesIterator.hasNext() && clusterContainsFamily == null) {
            clusterContainsFamily = nodesIterator.next();
            if (!clusterContainsFamily.getVariables().containsAll(decisionFamily)) {
                clusterContainsFamily = null;
            }
        }
        return clusterContainsFamily;
    }

    public List<ClusterOfVariables> getClustersContainsFamily (List<Variable> decisionFamily)
    {
        List<ClusterOfVariables> clustersContainsFamily = new ArrayList<>();
        for (ClusterOfVariables clique : getNodes()) {
            if (clique.getVariables().containsAll(decisionFamily)) {
                clustersContainsFamily.add(clique);
            }
        }
        return clustersContainsFamily;
    }



    /**
     * @return The collection stored in this class: <code>ArrayList</code> of
     *         <code>ClusterOfVariables</code>
     */
    public List<ClusterOfVariables> getRootClusters ()
    {
        return rootClusters;
    }

    /**
     * @param variable <code>Variable</code>.
     * @param potential <code>Potential</code>.
     */
    public void introduceFindingPotential (Variable variable, Potential potential)
    {
    }

    public void increaseNumNodes ()
    {
        numClusters++;
    }

    /** @param cluster <code>ClusterOfVariables</code>. */
    public void setClusterAsRoot (ClusterOfVariables cluster)
    {
        rootClusters.add (cluster);
    }

    /** @param cluster <code>ClusterOfVariables</code>. */
    protected void removeClusterAsRoot (ClusterOfVariables cluster)
    {
        rootClusters.remove (cluster);
    }

    /** @return numClusters <code>int</code> */
    public int getNumNodes ()
    {
        return numClusters;
    }

    /**
     * @return The collection stored in this class: <code>ArrayList</code> of
     *         <code>VariableEliminationOrder</code>
     */
    protected List<Variable> getVariableEliminationOrder () {
        return variableEliminationOrder;
    }

    protected void addVariableEliminationOrder (Variable variable){
        variableEliminationOrder.add(variable);
    }

    public void setDecisionVariables(ArrayList<Variable> decisionVariables) {
        this.decisionVariables = decisionVariables;
    }

    protected void emptyVariableEliminationOrder () {
        variableEliminationOrder.clear();
    }

    protected List<Variable> getDecisionVariables() {
        return decisionVariables;
    }

    protected List<ClusterOfVariables> getVisitedCliques() {
        return visitedCliques;
    }

    protected void addVisitedClique(ClusterOfVariables clique) {
        visitedCliques.add(clique);
    }

    protected void emptyVisitedCliques() {
        visitedCliques = new ArrayList<>();
    }

    protected void setDecisionRootTreated(List<ClusterOfVariables> decisionRootTreated) {
        this.decisionRootTreated = new ArrayList<>(decisionRootTreated);
    }

    protected List<ClusterOfVariables> getDecisionRootTreated() {
        return decisionRootTreated;
    }

    protected void emptyDecisionRootTreated() {
        decisionRootTreated = new ArrayList<>();
    }

    protected void addDecisionRootTreated(ClusterOfVariables clique) {
        decisionRootTreated.add(clique);
    }

    public ClusterOfVariables getDecisionRootBeingTreated() {
        return decisionRootBeingTreated;
    }

    public void setDecisionRootBeingTreated(ClusterOfVariables decisionRootBeingTreated) {
        this.decisionRootBeingTreated = decisionRootBeingTreated;
    }

    public Variable getDecisionRootBeingTreatedVariable() {
        return decisionRootBeingTreatedVariable;
    }

    public void setDecisionRootBeingTreatedVariable(Variable decisionRootBeingTreatedVariable) {
        this.decisionRootBeingTreatedVariable = decisionRootBeingTreatedVariable;
    }

    public List<Variable> getDecisionRootAlredyTreatedVariable() {
        return decisionRootAlredyTreatedVariable;
    }

    public void addDecisionRootAlredyTreatedVariable(Variable decisionRootBeingTreatedVariable) {
        this.decisionRootAlredyTreatedVariable.add(decisionRootBeingTreatedVariable);
    }

    public List<ClusterOfVariables> getDecisionRootBeingTreatedNeighbours() {
        return decisionRootBeingTreatedNeighbours;
    }

    public void addDecisionRootBeingTreatedNeighbours(List<ClusterOfVariables> decisionRootBeingTreatedNeighbours) {
        this.decisionRootBeingTreatedNeighbours.addAll(decisionRootBeingTreatedNeighbours);
    }

    public List<Variable> getDecisionRootBeingTreatedFamily() {
        return decisionRootBeingTreatedFamily;
    }

    public void setDecisionRootBeingTreatedFamily(List<Variable> decisionRootBeingTreatedFamily) {
        this.decisionRootBeingTreatedFamily = new ArrayList<>(decisionRootBeingTreatedFamily);
    }

    protected void setIsLastDecision (boolean isLastDecision) {
        this.isLastDecision = isLastDecision;
    }

    protected boolean getIsLastDecision () {
        return isLastDecision;
    }

    public void setIsFirstDecision(boolean isFirstDecision) {
        this.isFirstDecision = isFirstDecision;
    }

    public boolean getIsFirstDecision() {
        return isFirstDecision;
    }

    public void setPreviousRoot(ClusterOfVariables previousRoot) {
        this.previousRoot = previousRoot;
    }

    public ClusterOfVariables getPreviousRoot() {
        return previousRoot;
    }

    public void setPathCalculated(boolean pathCalculated) {
        this.pathCalculated = pathCalculated;
    }

    public boolean isPathCalculated() {
        return pathCalculated;
    }

    public List<TablePotential> getAllPreviousUtilities() {
        return allPreviousUtilities;
    }

    public void setAlgorithmRefinementLIMD(boolean algorithmRefinementLIMID) {
        this.algorithmRefinementLIMID = algorithmRefinementLIMID;
    }

    public boolean getAlgorithmRefinementLIMD() {
        return algorithmRefinementLIMID;
    }

    public void addPreviousMessageToBeDeleted (ClusterOfVariables node,
                                               ClusterOfVariables previousMessageKey) {
        List<ClusterOfVariables> previousMessagesKeys = previousMessagesToBeDeleted.get(node);
        if (previousMessagesKeys == null) {
            previousMessagesKeys = new ArrayList<>();
        }
        previousMessagesKeys.add(previousMessageKey);
        previousMessagesToBeDeleted.put(node, previousMessagesKeys);
    }

    public void emptyPreviousMessageToBeDeleted () {
        previousMessagesToBeDeleted = new HashMap<>();
    }

    public List<ClusterOfVariables> getPreviousMessageToBeDeleted (ClusterOfVariables node) {
        return previousMessagesToBeDeleted.get(node);
    }

    public void updateMaxClusterForestSize(String cliqueName,
                                           HashMap<ClusterOfVariables, List<List<TablePotential>>> cliquePotentials) {
        // Auxiliary  variables
        long sizeCPTJT = 0;
        long sizeVariablesJT = 0;
        // Update probNet size. At this point, potentials already includes the prior potentials
        // and it includes all the messages coming from other cliques.
        // Each clique contains also its own previous messages
        try {
            for (ClusterOfVariables potentialsKey : cliquePotentials.keySet()) {
                for (List<TablePotential> potentials : cliquePotentials.get(potentialsKey)) {
                    for (Potential potential : potentials) {
                        if (potential != null) {
                            sizeCPTJT += potential.getCPT().getTableSize() * (8);
                            sizeVariablesJT += potential.getVariables().size() * (8);
                        }
                    }
                }
            }
            for (ClusterOfVariables clique : getNodes()) {
                // Prior potentials of the clique in process are include in the potentials variable received
                // that is sent because is local to collectEvidence
               // So we sum all the potentials of the cliques but of the one being process
                if (clique.getName().compareTo(cliqueName) != 0) {
                    for (Potential potential : clique.priorPotentials) {
                        sizeCPTJT += potential.getCPT().getTableSize() * (8);
                        sizeVariablesJT += potential.getVariables().size() * (8);
                    }
                }
                // If it is a LIMID, it could have previous messages stored
                for (ClusterOfVariables potentialsKey : clique.previousMessage.keySet()) {
                    for (List<TablePotential> potentials : clique.previousMessage.get(potentialsKey)) {
                        for (Potential potential : potentials) {
                            if (potential != null) {
                                sizeCPTJT += potential.getCPT().getTableSize() * (8);
                                sizeVariablesJT += potential.getVariables().size() * (8);
                            }
                        }
                    }
                }
            }
        } catch (NonProjectablePotentialException | WrongCriterionException e) {
            e.printStackTrace();
        }


        if (sizeCPTJT > maxProbNetSizeCPTJT) {
            maxProbNetSizeCPTJT = sizeCPTJT;
        }
        if (sizeVariablesJT > maxProbNetSizeVarJT) {
            maxProbNetSizeVarJT = sizeVariablesJT;
        }
    }

    public void setMeasureSize(boolean measureSizeJT) {
        this.measureSizeJT = measureSizeJT;
    }

    public void setMeasureTime(boolean measureTimeJT) {
        this.measureTimeJT = measureTimeJT;
    }

    public boolean getMeasureTime() {
        return measureTimeJT;
    }

    public boolean getMeasureSize() {
        return measureSizeJT;
    }

    public long getMaxProbNetSizeCPT() {
        return maxProbNetSizeCPTJT;
    }

    public long getMaxProbNetSizeVar() {
        return maxProbNetSizeVarJT;
    }

    public void initializeMaxProbNetSizeCPT() {
        this.maxProbNetSizeCPTJT = Long.MIN_VALUE;
    }

    public void initializeMaxProbNetSizeVar() {
        this.maxProbNetSizeVarJT = Long.MIN_VALUE;
    }

}